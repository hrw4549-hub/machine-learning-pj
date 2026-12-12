"""Expand recovery actions at long range and score sustained coverage near the goal."""
from __future__ import annotations

import numpy as np

from evaluate_escape import SETTINGS, candidates, clearance, error, pose, rotation, score
from evaluate_long_push import RecoveryPlanner
from contact_path import BOXES, CLEARANCE, MAX_TRAVEL, RIM, STAGING, segment_points

THRESHOLD = .95
HOLD_STEPS = 10
FINE_FLOOR = .90
MIN_IMPROVEMENT = .003
MIN_LOCAL_RADIUS = .0025


class FinishPlanner(RecoveryPlanner):
    def action(self, env, step, coverage):
        if self.pending and self.decisions[-1]["choice"] in ("finish", "finish_hold"):
            return self.pending.popleft()
        return super().action(env, step, coverage)

    def propose(self, env, step, coverage, limit):
        if coverage >= FINE_FLOOR and self.finish(env, step, coverage, limit):
            return
        super().propose(env, step, coverage, limit)

    def finish(self, env, step, coverage, limit):
        if limit <= HOLD_STEPS:
            return False

        tip = env.tip_pos()[:2].copy()
        fork = self.fork
        self.sync(env)
        first_action = fork.execute_xy(tip)
        hold_first = (*fork.tip_pos(), *fork.block_pose()[0], float(fork.coverage()))
        steady = min(hold_first[-1], self.hold_minimum(tip, HOLD_STEPS - 1))
        if steady >= THRESHOLD:
            self.pending.extend([first_action] * HOLD_STEPS)
            self.expected_first = hold_first
            self.decisions.append({"choice": "finish_hold", "step": step, "coverage": coverage,
                                   "actions": HOLD_STEPS, "predicted_floor": steady})
            return True
        best = max(coverage, steady) + MIN_IMPROVEMENT
        choice = None

        xy, yaw = pose(env, self.rp)
        plans = candidates(self.rp, xy, yaw, tip, coverage, penetrations=(.0025, .005, .009, .014))
        for plan in plans:
            actions, valid, first = self.find_targets(env, plan, limit - HOLD_STEPS)
            if valid:
                hold = fork.tip_pos()[:2].copy()
                floor = self.hold_minimum(hold)
                if (floor >= THRESHOLD or floor > best) and (choice is None or floor > choice[0]):
                    choice = floor, actions, first, hold

        # Also test small nudges from the current contact, without a full re-approach.
        for radius in (MIN_LOCAL_RADIUS, 2 * MIN_LOCAL_RADIUS):
            for theta in np.arange(8) * (np.pi / 4):
                self.sync(env)
                target = tip + radius * np.array([np.cos(theta), np.sin(theta)])
                initial_contacts = fork.contact_substep_samples
                action = fork.execute_xy(target)
                first = (*fork.tip_pos(), *fork.block_pose()[0], float(fork.coverage()))
                if fork.contact_substep_samples == initial_contacts:
                    continue
                hold = fork.tip_pos()[:2].copy()
                floor = self.hold_minimum(hold)
                if (floor >= THRESHOLD or floor > best) and (choice is None or floor > choice[0]):
                    choice = floor, [action], first, hold

        if choice is None:
            return False
        floor, actions, self.expected_first, hold = choice
        self.pending.extend(actions)
        if floor >= THRESHOLD:
            self.pending.extend([hold] * HOLD_STEPS)
        self.unproductive = 0
        self.previous_tip = tip
        self.decisions.append({"choice": "finish", "step": step, "coverage": coverage,
                               "actions": len(self.pending), "predicted_floor": floor})
        return True

    def hold_minimum(self, xy, steps=HOLD_STEPS):
        values = []
        for _ in range(steps):
            self.fork.execute_xy(xy)
            values.append(float(self.fork.coverage()))
        return min(values)


class ReachPlanner(RecoveryPlanner):
    def propose(self, env, step, coverage, limit):
        # Only extend the approach when the recovery planner has no push.
        super().propose(env, step, coverage, limit)
        if self.decisions[-1]["choice"] in ("wait", "retreat"):
            self.reach(env, step, coverage, limit)

    def reach(self, env, step, coverage, limit):
        if coverage >= FINE_FLOOR:
            return
        xy, yaw = pose(env, self.rp)
        tip = env.tip_pos()[:2].copy()
        basis = rotation(yaw)
        boxes = BOXES * self.rp.SCALE
        outline = RIM * self.rp.SCALE
        origin = (outline.min(axis=0) + outline.max(axis=0)) / 2
        local_tip = (tip - xy) @ basis
        radius = float(np.linalg.norm(outline - origin, axis=1).max()) + STAGING
        ray = local_tip - origin
        distance = np.linalg.norm(ray)
        if distance <= MAX_TRAVEL - radius:
            return

        # A staging point just outside the bounding T circle makes the remainder
        # a short ordinary contact path. Check the entire extra leg for clearance.
        staging_radius = radius + .025
        if distance <= staging_radius:
            return
        local_staging = origin + ray * (staging_radius / distance)
        if np.any(clearance(segment_points(local_tip, local_staging, .0015), boxes) < CLEARANCE):
            return
        staging = local_staging @ basis.T + xy
        before = error(self.rp, xy, yaw, coverage)
        best = None
        for plan in candidates(self.rp, xy, yaw, staging, coverage, penetrations=SETTINGS["depths_m"]):
            plan["waypoints"].insert(0, staging.tolist())
            actions, valid, first = self.find_targets(env, plan, limit)
            if not valid:
                continue
            gain = before - score(self.fork, self.rp)
            if gain >= SETTINGS["min_gain_m"] and (best is None or gain > best[0]):
                best = gain, actions, first
        if best is None:
            return
        gain, actions, self.expected_first = best
        self.pending.clear()
        self.pending.extend(actions)
        self.unproductive = 0
        self.previous_tip = tip
        self.decisions[-1] = {"choice": "reach", "step": step, "coverage": coverage,
                              "actions": len(actions), "gain": gain}


class FinishAndReachPlanner(FinishPlanner, ReachPlanner):
    """Use the two changes at their respective points in recovery."""
