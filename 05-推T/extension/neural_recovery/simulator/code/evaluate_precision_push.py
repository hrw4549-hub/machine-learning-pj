"""Adaptive push length and early stop, with complete-rollout verification."""
from time import perf_counter

import numpy as np

from direct_approach import DirectApproachPlanner
from disturbance_portfolio import Replay, choose, final_floor, run_commands, verify_replay
from evaluate_escape import SETTINGS, STEPS, score
from terminal_hold import TerminalHoldPlanner


def replay(env, trace, prefix, end=STEPS):
    return run_commands(env, prefix, Replay(trace[len(prefix):end]), end=end)


POSITION_TOLERANCE = SETTINGS["min_gain_m"]


COVERAGE_TOLERANCE = .005


MIN_ACTION_DISTANCE = .002


SETTLE = SETTINGS["settle_steps"]


class PrecisionPushPlanner(TerminalHoldPlanner):
    """Preview earlier stop points and millimeter adjustments to a chosen push."""

    def propose(self, env, step, coverage, limit):
        super().propose(env, step, coverage, limit)
        decision = self.decisions[-1]
        if decision["choice"] not in ("push", "deep_push") or len(self.pending) < SETTLE + 1:
            return
        actions = list(self.pending)
        proposal = self.refine(env, actions, coverage)
        if proposal is None:
            return
        adjusted, first, details = proposal
        self.pending.clear()
        self.pending.extend(adjusted)
        self.expected_first = first
        decision.update(actions=len(adjusted), precision={"step": step, **details})

    def refine(self, env, actions, coverage):
        fork = self.fork
        current_error = score(env, self.rp)
        self.sync(env)
        checkpoints = []
        for index, target in enumerate(actions):
            delta = np.asarray(target) - fork.tip_pos()[:2]
            distance = float(np.linalg.norm(delta))
            contacts = fork.contact_substep_samples
            fork.execute_xy(target)
            if (index + SETTLE < len(actions) and distance >= MIN_ACTION_DISTANCE
                    and fork.contact_substep_samples > contacts):
                checkpoints.append((index, delta / distance, distance))
        if not checkpoints:
            return None

        nominal_error = score(fork, self.rp)
        nominal_coverage = float(fork.coverage())
        nominal_gain = current_error - nominal_error
        best_rank = (nominal_coverage >= .95, nominal_gain / np.sqrt(len(actions)), -len(actions))
        best = None
        # Check the start and end of the actual contact interval. Near the goal,
        # use a smaller adjustment to avoid undoing alignment.
        adjustment = .002 if coverage >= .83 else .004
        endpoints = [checkpoints[0], checkpoints[-1]] if len(checkpoints) > 1 else checkpoints
        for index, direction, distance in endpoints:
            increment = min(adjustment, distance / 2)
            for offset in (-increment, 0., increment):
                trial = self.preview_stop(env, actions[:index], actions[index] + offset * direction)
                if trial is None:
                    continue
                adjusted, first, settled_floor = trial
                endpoint_error = score(fork, self.rp)
                gain = current_error - endpoint_error
                if (settled_floor + COVERAGE_TOLERANCE < nominal_coverage
                        or endpoint_error > nominal_error + POSITION_TOLERANCE
                        or any(settled_floor < threshold <= nominal_coverage for threshold in (.90, .95))):
                    continue
                rank = settled_floor >= .95, gain / np.sqrt(len(adjusted)), -len(adjusted)
                if rank > best_rank:
                    best_rank = rank
                    best = adjusted, first, {
                        "changed_action": index + 1, "delta_mm": offset * 1000,
                        "steps_saved": len(actions) - len(adjusted),
                        "nominal_coverage": nominal_coverage, "settled_floor": settled_floor,
                    }
        return best

    def preview_stop(self, env, prefix, target):
        fork = self.fork
        self.sync(env)
        actions = []
        first = None
        for command in (*prefix, target):
            contacts = fork.contact_substep_samples
            actions.append(fork.execute_xy(command))
            if first is None:
                first = (*fork.tip_pos(), *fork.block_pose()[0], float(fork.coverage()))
        if fork.contact_substep_samples == contacts:
            return None
        hold = fork.tip_pos()[:2].copy()
        floors = []
        for _ in range(SETTLE):
            actions.append(fork.execute_xy(hold))
            floors.append(float(fork.coverage()))
        return actions, first, min(floors)


class PrecisionDirectPlanner(PrecisionPushPlanner, DirectApproachPlanner):
    """Refine the push while preserving the shorter approach when selected."""


def evaluate(env, fork, rp, record, restore):
    trace = record["actual"]
    boundary = record["reset"]["after_step"]
    baseline_floor = final_floor(trace)
    result = {"seed": record["seed"], "boundary": boundary, "baseline_floor": baseline_floor,
              "selected_floor": baseline_floor, "candidate_floor": None,
              "selected_trace": None, "edits": []}
    if baseline_floor >= .95:
        return result

    started = perf_counter()
    restore(env, rp, record)
    planner = PrecisionDirectPlanner if record["selected"] == "direct" else PrecisionPushPlanner
    controller = planner(fork, rp)
    candidate = run_commands(env, trace[:boundary], controller)
    result["candidate_floor"] = final_floor(candidate)
    result["edits"] = [d["precision"] for d in controller.decisions if "precision" in d]
    if choose(trace, candidate):
        restore(env, rp, record)
        actual = replay(env, candidate, trace[:boundary])
        verify_replay({"seed": record["seed"], "trace": candidate}, {"trace": actual}, STEPS)
        result.update(selected_floor=final_floor(actual), selected_trace=actual)
    result["elapsed_s"] = perf_counter() - started
    return result
