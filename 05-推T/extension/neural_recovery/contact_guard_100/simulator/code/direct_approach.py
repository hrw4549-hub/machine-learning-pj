"""Skip redundant collinear approach waypoints when physics preserves the push."""
from __future__ import annotations

import numpy as np

from evaluate_escape import score
from terminal_hold import TerminalHoldPlanner

LOW_COVERAGE = .83
MIN_SAVED_STEPS = 2


def corners(start, waypoints):
    if len(waypoints) < 2:
        return waypoints
    points = np.vstack((start, waypoints))
    edges = np.diff(points, axis=0)
    n = np.maximum(np.linalg.norm(edges, axis=1, keepdims=True), 1e-12)
    directions = edges / n
    keep = np.linalg.norm(np.diff(directions, axis=0), axis=1) > 1e-8
    return [point for point, selected in zip(waypoints, [*keep, True]) if selected]


class DirectApproachPlanner(TerminalHoldPlanner):
    def find_targets(self, env, plan, limit):
        return self.compare_approach(env, plan, limit, super().find_targets)

    def long_push(self, env, plan, limit):
        return self.compare_approach(env, plan, limit, super().long_push)

    def compare_approach(self, env, plan, limit, preview):
        rp = self.rp
        if float(env.coverage()) >= LOW_COVERAGE:
            return preview(env, plan, limit)

        points = corners(env.tip_pos()[:2], plan["waypoints"])
        if len(points) == len(plan["waypoints"]):
            return preview(env, plan, limit)

        shortcut = {**plan, "waypoints": points}
        quick, feasible, _ = preview(env, shortcut, limit)
        if not feasible:
            return preview(env, plan, limit)
        fast_error = score(self.fork, rp)
        fast_coverage = float(self.fork.coverage())

        original, valid, first = preview(env, plan, limit)
        if (not valid and fast_error < score(env, rp)) or (
            valid and len(quick) + MIN_SAVED_STEPS <= len(original)
            and fast_error <= score(self.fork, rp)
            and fast_coverage >= float(self.fork.coverage()) - .01
        ):
            return preview(env, shortcut, limit)
        return original, valid, first
