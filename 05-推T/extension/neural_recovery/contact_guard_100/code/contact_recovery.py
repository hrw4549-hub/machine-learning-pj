"""Contact alternatives for the learned Push-T recovery selector."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from mixture import SCALE, inputs, rotate
from recovery_blend import predicted_overlap

DECISION_AGE = 24
MAX_APPROACH = 16
MAX_ROUTE = 24
MODES = ("keep", "translate", "turn", "opening")
FEATURES = 39


@dataclass
class Route:
    mode: int
    waypoints: np.ndarray
    push: np.ndarray
    max_push: int
    contact: np.ndarray
    direction: np.ndarray

    def descriptor(self, pose):
        local = rotate(self.contact - pose[2:4], -pose[4])
        direction = rotate(self.direction, -pose[4])
        distance = np.linalg.norm(np.diff(np.vstack((pose[:2], self.waypoints)), axis=0), axis=1).sum()
        return [*np.eye(len(MODES))[self.mode], *(local * SCALE), *direction,
                distance * SCALE, len(self.waypoints) / MAX_APPROACH, self.max_push / MAX_ROUTE]


def scene_features(pose, history, guess, remaining, budget, route_descriptor):
    first, last = history[0], history[-1]
    return np.concatenate((
        inputs(np.stack((last[0], pose)))[-1],
        (pose[2:4] - first[0][2:4]) * SCALE,
        [np.sin(pose[4] - first[0][4]), guess, guess - first[1],
         guess - history[-9][1], max(item[1] for item in history),
         remaining / 150, budget / 150],
        route_descriptor,
        (pose[:2] - first[0][:2]) * SCALE,
        (pose[2:4] - history[-9][0][2:4]) * SCALE,
    )).astype(np.float32)


def routes(pose, previous, opening, rp):
    """Generate collision-clear approach targets without any simulated previews."""
    from contact_path import BOXES, RIM, approach_paths, clearance, rotation, segment_points

    tip, xy, angle = pose[:2], pose[2:4], pose[4]
    basis = rotation(angle)
    boxes = BOXES * rp.SCALE
    outline = RIM * rp.SCALE
    contacts, directions = [], []
    for edge, a in enumerate(outline):
        b = outline[(edge + 1) % len(outline)]
        tangent = (b - a) / np.linalg.norm(b - a)
        for fraction in (.30, .70):
            contacts.append(a + fraction * (b - a))
            directions.append([tangent[1], -tangent[0]])
    contacts, directions = np.asarray(contacts), np.asarray(directions)
    starts = contacts - .019 * directions
    opening_ok = opening is not None and clearance(opening["staging"], boxes) >= .023
    if opening_ok:
        starts = np.vstack((starts, opening["staging"]))
    center_offset = np.array([0., -40.7142857]) * rp.SCALE
    goal_center = rp.CENTER + rotation(rp.GOAL_YAW) @ center_offset
    goal_delta = goal_center - xy - basis @ center_offset
    desired = goal_delta / max(float(np.linalg.norm(goal_delta)), .015)
    angle_error = (rp.GOAL_YAW - angle + np.pi) % (2 * np.pi) - np.pi
    local_tip = (tip - xy) @ basis
    nearest = np.linalg.norm(contacts - local_tip, axis=1).argmin()
    options, back = [], None
    for index, distance, path in approach_paths(local_tip, starts, boxes):
        points = np.concatenate([segment_points(a, b, .027) for a, b in zip(path[:-1], path[1:])])
        waypoints = points @ basis.T + xy
        if len(points) > MAX_APPROACH or np.any(np.abs(waypoints - rp.CENTER) > .222):
            continue
        if opening_ok and index == len(contacts):
            push = np.asarray(opening["push"]) @ basis.T + xy
            if np.all(np.abs(push - rp.CENTER) <= .222):
                back = Route(3, waypoints, push, len(push), waypoints[-1], (push[-1] - waypoints[-1]) / max(np.linalg.norm(push[-1] - waypoints[-1]), 1e-6))
            continue
        point, inward = contacts[index], directions[index]
        if (index // 2 == nearest // 2 and clearance(local_tip, boxes) < .025
                and np.linalg.norm(previous[:2] - tip) > .004):
            continue
        push = (point + .035 * inward) @ basis.T + xy
        if np.any(np.abs(push - rp.CENTER) > .222):
            continue
        direction = inward @ basis.T
        offset = point - center_offset
        torque = (offset[0] * inward[1] - offset[1] * inward[0]) / .060
        align = float(desired @ direction)
        cost = 1.8 * distance
        options.append((align + .25 * torque * np.sin(angle_error) - cost,
                        1.15 * torque * np.sin(angle_error) + .32 * align - cost,
                        index, waypoints, push, point @ basis.T + xy, direction))
    selected = []
    if options:
        for mode in (1, 2):
            remaining = [item for item in options if not selected or item[2] // 2 != selected[0][0] // 2]
            if remaining:
                _, _, index, path, push, contact, direction = max(remaining, key=lambda item: item[mode - 1])
                selected.append((index, Route(mode, path, push[None], 7, contact, direction)))
    return [route for _, route in selected] + ([] if back is None else [back])


class ContactRecovery:
    def __init__(self, blend, rp, opening):
        self.blend, self.rp, self.opening = blend, rp, opening

    def reset(self, seed):
        self.blend.reset(seed)
        self.history = deque(maxlen=self.blend.budget)
        self.route = None
        self.approach = self.pushed = 0
        self.index = 0
        self.mode = 0

    @property
    def stopped_target(self):
        return self.blend.stopped_target if self.route is None else None

    def prepare(self, pose):
        guess = predicted_overlap(self.blend.base, pose)
        age = self.blend.age
        alternatives = []
        if guess < .80:
            alternatives = routes(pose, self.history[-9][0], self.opening, self.rp)
        keep = np.r_[np.eye(len(MODES))[0], np.zeros(7)]
        descriptions = [keep, *(route.descriptor(pose) for route in alternatives)]
        features = np.stack([scene_features(pose, self.history, guess, self.blend.budget - age,
                                          self.blend.budget, descriptor)
                             for descriptor in descriptions])
        return features, alternatives

    def select(self, route):
        self.route = route
        self.mode = route.mode

    def finish(self):
        self.route = None
        self.blend.base.pending.clear()

    def action(self, env, pose):
        if self.blend.age < DECISION_AGE:
            self.history.append((pose, predicted_overlap(self.blend.base, pose)))
        route = self.route
        if route is None:
            return self.blend.action(env, pose)
        command = self.route_action(pose)
        if command is None:
            self.finish()
            return self.blend.action(env, pose)
        self.blend.base.history.append(pose)
        self.blend.base.previous = pose
        self.blend.age += 1
        return command

    def route_action(self, pose):
        route = self.route
        if self.approach + self.pushed >= MAX_ROUTE:
            return None
        while self.index < len(route.waypoints) and np.linalg.norm(pose[:2] - route.waypoints[self.index]) < .005:
            self.index += 1
        if self.index < len(route.waypoints):
            if self.approach >= MAX_APPROACH:
                return None
            self.approach += 1
            return route.waypoints[self.index]
        if self.pushed >= route.max_push:
            return None
        command = route.push[min(self.pushed, len(route.push) - 1)]
        self.pushed += 1
        return command
