"""Original geometric contact search for the delivered planner."""
from collections import deque

import numpy as np

from contact_path import BOXES, candidates, clearance, rotation
from simulation_state import LocalPreview


STEPS = 300


SETTINGS = {
    "depths_m": (.007, .016, .027),
    "yaw_weight": .040, "overlap_weight": .017, "travel_weight": .01,
    "target_coverage": .969, "hold_floor": .952, "min_gain_m": .00022,
    "push_steps": 3, "settle_steps": 2, "approach_budget": 18,
}


def pose(env, rp):
    xyz, matrix = env.block_pose()
    return xyz[:2], float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def error(rp, xy, yaw, coverage):
    # Center of mass is offset from the coordinate origin at the top of the T.
    com_offset = np.array([0., -40.7142857 * rp.SCALE])
    delta = xy - rp.CENTER + (rotation(yaw) - rotation(rp.GOAL_YAW)) @ com_offset
    angle = abs((yaw - rp.GOAL_YAW + np.pi) % (2 * np.pi) - np.pi)
    return (float(np.linalg.norm(delta)) + SETTINGS["yaw_weight"] * angle
            + SETTINGS["overlap_weight"] * (1 - coverage))


def score(env, rp):
    xy, yaw = pose(env, rp)
    return error(rp, xy, yaw, float(env.coverage()))


class Planner:
    def __init__(self, fork, rp):
        self.fork = fork
        self.sync = LocalPreview(fork).sync_fork
        self.rp = rp
        self.pending = deque()
        self.unproductive = 0
        self.decisions = []
        self.previous_tip = None
        self.last_escape = -20
        self.hold = None
        self.expected_first = None

    def clear(self):
        self.pending.clear()
        self.hold = None
        self.expected_first = None
        self.unproductive = 0
        self.previous_tip = None
        self.last_escape = -20

    def find_targets(self, env, plan, limit):
        self.sync(env)
        fork = self.fork
        tip = fork.tip_pos()[:2]
        cov = float(fork.coverage())
        before_contact = fork.contact_substep_samples
        start = fork.block_pose()[0][:2]
        actions = []
        first_state = None

        def execute(target):
            nonlocal first_state
            actions.append(fork.execute_xy(target))
            if first_state is None:
                first_state = (*fork.tip_pos(), *fork.block_pose()[0], float(fork.coverage()))

        for waypoint in plan["waypoints"]:
            while np.linalg.norm(tip - waypoint) > .0045:
                if len(actions) >= min(SETTINGS["approach_budget"], limit - 1):
                    return actions, False, None
                execute(waypoint)
                tip = fork.tip_pos()[:2]
            if np.linalg.norm(fork.block_pose()[0][:2] - start) > .012:
                return actions, False, None
        for _ in range(min(SETTINGS["push_steps"], limit - len(actions))):
            execute(plan["end_xy"])
            cov = float(fork.coverage())
            if cov >= SETTINGS["target_coverage"]:
                break
        if fork.contact_substep_samples <= before_contact:
            return actions, False, None
        hold = fork.tip_pos()[:2].copy()
        for _ in range(min(SETTINGS["settle_steps"], limit - len(actions))):
            execute(hold)
        return actions, bool(actions), first_state

    def propose(self, env, step, coverage, limit):
        rp = self.rp
        xy, yaw = pose(env, rp)
        tip = env.tip_pos()[:2]
        depths = SETTINGS["depths_m"] if coverage < .83 else (.0025, .005, .009, .014)
        if self.unproductive >= 1:
            depths = (*depths, .037)

        goal = rp.tee_pieces(rp.CENTER, rotation(rp.GOAL_YAW))

        def rank(x, a, distance):
            predicted = rp.measured_coverage(rp.tee_pieces(x, rotation(a)), goal)
            return -error(rp, x, a, predicted) - SETTINGS["travel_weight"] * distance

        plans = candidates(rp, xy, yaw, tip, coverage, penetrations=depths, rank=rank)
        if self.unproductive:
            by_overlap = candidates(rp, xy, yaw, tip, coverage, penetrations=depths)
            seen = {(p["edge"], p["fraction"], p["push_m"]) for p in plans}
            plans.extend(p for p in by_overlap if (p["edge"], p["fraction"], p["push_m"]) not in seen)
        now = error(rp, xy, yaw, coverage)
        picks = []
        for index, plan in enumerate(plans):
            actions, valid, first_state = self.find_targets(env, plan, limit)
            final_cov = float(self.fork.coverage())
            gain = now - score(self.fork, rp)
            if valid:
                end_pose = self.fork.tip_pos()[:2]
                travel = float(np.linalg.norm(end_pose - tip))
                backtracking = (self.previous_tip is not None and
                                np.linalg.norm(end_pose - self.previous_tip) < .009 and travel > .009)
                quality = gain - .00005 * len(actions) - (.001 if backtracking else 0)
                held = final_cov >= SETTINGS["target_coverage"]
                if gain >= SETTINGS["min_gain_m"] or held:
                    picks.append(((held, quality, -index), actions, gain, plan, first_state))
        if picks:
            _, actions, gain, plan, self.expected_first = max(picks, key=lambda item: item[0])
            self.pending.extend(actions)
            self.previous_tip = tip.copy()
            self.unproductive = 0
            self.decisions.append({"choice": "push", "coverage": coverage, "gain": gain,
                                   "edge": plan["edge"], "depth": plan["push_m"], "actions": len(actions)})
        else:
            self.unproductive += 1
            if self.unproductive >= 2 and coverage < SETTINGS["hold_floor"] and step - self.last_escape >= 12:
                actions = self.retreat(env, tip, xy, yaw, coverage, limit)
                if actions:
                    self.pending.extend(actions)
                    self.last_escape = step
                    self.decisions.append({"choice": "retreat", "coverage": coverage})
                    return
            self.pending.extend([tip.copy()] * min(12, limit))
            self.decisions.append({"choice": "wait", "coverage": coverage, "plans": len(plans)})

    def retreat(self, env, tip, xy, yaw, coverage, limit):
        basis = rotation(yaw)
        boxes = BOXES * self.rp.SCALE
        center = xy + basis @ np.array([0., -.0366])
        radial = tip - center
        angle = float(np.arctan2(radial[1], radial[0]))
        headings = angle + np.deg2rad([0, -45, 45, -90, 90, 180])
        directions = np.column_stack((np.cos(headings), np.sin(headings)))
        targets = np.clip(tip + directions * .042, -.222, .222)
        predicted_margin = clearance((targets - xy) @ basis, boxes)
        best = None
        for index in np.argsort(-predicted_margin, kind="stable")[:4]:
            self.sync(env)
            actions = [self.fork.execute_xy(targets[index]) for _ in range(min(4, limit))]
            end_tip = self.fork.tip_pos()[:2]
            end_xy, end_yaw = pose(self.fork, self.rp)
            margin = float(clearance((end_tip - end_xy) @ rotation(end_yaw), boxes))
            motion = np.linalg.norm(end_xy - xy)
            if motion < .006 and float(self.fork.coverage()) >= coverage - .025 and margin >= .024:
                key = margin - 2 * motion
                if best is None or key > best[0]:
                    best = key, actions
        return best[1] if best is not None else []

    def action(self, env, step, coverage):
        if coverage >= SETTINGS["target_coverage"] or (self.hold is not None and coverage >= SETTINGS["hold_floor"]):
            if self.hold is None:
                self.hold = env.tip_pos()[:2].copy()
                self.pending.clear()
            return self.hold
        if self.hold is not None:
            self.hold = None
        if not self.pending:
            self.propose(env, step, coverage, STEPS - step + 1)
        return self.pending.popleft()
