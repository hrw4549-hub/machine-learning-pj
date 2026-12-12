"""Replace the closing actions only after verifying a complete terminal hold."""
from __future__ import annotations

import numpy as np

from evaluate_escape import STEPS, candidates, pose
from recovery_finish import FinishAndReachPlanner, HOLD_STEPS, MIN_LOCAL_RADIUS, THRESHOLD

TERMINAL_WINDOW = 30
QUERY_STRIDE = 4
MIN_COVERAGE = .88
# A margin above the reported threshold absorbs numerical rounding at the boundary.
ACCEPT_FLOOR = THRESHOLD + .0001


class TerminalHoldPlanner(FinishAndReachPlanner):
    def action(self, env, step, coverage):
        terminal = self.terminal_action(env, step, coverage)
        return super().action(env, step, coverage) if terminal is None else terminal

    def terminal_action(self, env, step, coverage):
        remaining = STEPS - step + 1
        if self.decisions and self.decisions[-1]["choice"] == "terminal_hold":
            return self.pending.popleft()
        if (HOLD_STEPS <= remaining <= TERMINAL_WINDOW and coverage >= MIN_COVERAGE
                and (remaining - HOLD_STEPS) % QUERY_STRIDE == 0):
            proposal = self.terminal_plan(env, coverage, remaining)
            if proposal is not None:
                actions, first, floor = proposal
                self.pending.clear()
                self.pending.extend(actions)
                self.hold = None
                self.expected_first = first
                self.decisions.append({"choice": "terminal_hold", "step": step, "coverage": coverage,
                                       "actions": len(actions), "predicted_floor": floor})
                return self.pending.popleft()

    def terminal_plan(self, env, coverage, remaining):
        fork = self.fork
        tip = env.tip_pos()[:2].copy()
        self.sync(env)
        steady = self.evaluate_hold([], None, tip, remaining)
        if steady is not None or remaining == HOLD_STEPS:
            return steady

        best = None
        for radius in (MIN_LOCAL_RADIUS, 2 * MIN_LOCAL_RADIUS):
            for angle in np.arange(8) * (np.pi / 4):
                self.sync(env)
                contacts = fork.contact_substep_samples
                action = fork.execute_xy(tip + radius * np.array([np.cos(angle), np.sin(angle)]))
                if fork.contact_substep_samples == contacts:
                    continue
                first = (*fork.tip_pos(), *fork.block_pose()[0], float(fork.coverage()))
                proposal = self.evaluate_hold([action], first, fork.tip_pos()[:2].copy(), remaining)
                if proposal is not None and (best is None or proposal[-1] > best[-1]):
                    best = proposal
        if best is not None:
            return best

        xy, yaw = pose(env, self.rp)
        plans = candidates(self.rp, xy, yaw, tip, coverage, penetrations=(.0025, .005, .009, .014))
        for plan in plans:
            actions, valid, first = self.find_targets(env, plan, remaining - HOLD_STEPS)
            if valid:
                proposal = self.evaluate_hold(actions, first, fork.tip_pos()[:2].copy(), remaining)
                if proposal is not None and (best is None or proposal[-1] > best[-1]):
                    best = proposal
        return best

    def evaluate_hold(self, actions, first, xy, remaining):
        fork = self.fork
        actions = list(actions)
        floor = 1.
        hold_start = remaining - HOLD_STEPS
        for i in range(len(actions), remaining):
            actions.append(fork.execute_xy(xy))
            coverage = float(fork.coverage())
            if first is None:
                first = (*fork.tip_pos(), *fork.block_pose()[0], coverage)
            if i >= hold_start:
                if coverage < ACCEPT_FLOOR:
                    return None
                floor = min(floor, coverage)
        return actions, first, floor

