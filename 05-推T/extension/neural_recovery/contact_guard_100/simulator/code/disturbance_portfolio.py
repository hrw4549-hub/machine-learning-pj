"""Replay, baseline selection, and the exact-reset evaluation."""
from time import perf_counter

import numpy as np

import evaluate_escape as base
from direct_approach import DirectApproachPlanner
from simulation_state import ResetBlock
from terminal_hold import TerminalHoldPlanner

CONDITIONS = {"reset": 150, "late_reset": 210}


def verify_replay(reference, variant, count):
    for a, b in zip(reference["trace"][:count], variant["trace"][:count]):
        for field in ("step", "target_xy", "contact_samples"):
            assert a[field] == b[field], (reference["seed"], a["step"], field)
        for field in ("coverage", "tip_xyz", "block_xyz", "block_yaw"):
            np.testing.assert_allclose(a[field], b[field], rtol=0, atol=1e-8,
                                           err_msg=f"{reference['seed']} step {a['step']} {field}")


HOLD = 10


MIN_GAIN = .02


def run_commands(env, start, controller, *, end=base.STEPS):
    """Roll the controller from the current state and verify its selected previews."""
    trace = list(start)
    coverage = float(env.coverage())
    for step in range(len(trace) + 1, end + 1):
        target = env.execute_xy(controller.action(env, step, coverage))
        coverage = float(env.coverage())
        tip = env.tip_pos()
        xyz, rot = env.block_pose()
        if not np.isfinite([*tip, *xyz, coverage]).all() or not 0 <= coverage <= 1:
            raise ValueError(f"Invalid state at {step=}")
        if controller.expected_first is not None:
            error = float(np.max(np.abs(np.array(controller.expected_first) - [*tip, *xyz, coverage])))
            if error > 1e-8:
                raise ValueError(f"Physics preview diverged at step {step}: {error}")
            controller.decisions[-1]["first_step_error"] = error
            controller.expected_first = None
        trace.append({"step": step, "target_xy": target.tolist(), "coverage": coverage,
                      "tip_xyz": tip.tolist(), "block_xyz": xyz.tolist(),
                      "block_yaw": float(np.arctan2(rot[1, 0], rot[0, 0])),
                      "contact_samples": env.contact_substep_samples})
    return trace


def initial_segment(env, fork, rp, seed, step):
    env.reset_scene(rp.scene_for(seed))
    xyz, matrix = env.block_pose()
    controller = base.Planner(fork, rp)
    trace = run_commands(env, [], controller, end=step)
    return xyz.copy(), matrix.copy(), trace


def intervention(env, rp, initial_xyz, initial_rot, trace):
    xyz, _ = env.block_pose()
    tip = env.tip_pos()[:2]
    shapes = [np.float32(poly) for poly in rp.tee_pieces(initial_xyz[:2], initial_rot)]
    if any(np.abs(poly - rp.CENTER).max() > .205 for poly in shapes):
        return None
    if any(rp.cv2.pointPolygonTest(poly, tuple(tip), True) >= -.021 for poly in shapes):
        return None
    offset = tuple((initial_xyz - xyz)[:2])
    return ResetBlock(tuple(initial_xyz), tuple(map(tuple, initial_rot)), offset, len(trace))


def final_floor(trace):
    return min(row["coverage"] for row in trace[-HOLD:])


def choose(reference, alternate):
    if alternate is None:
        return False
    before, after = map(final_floor, (reference, alternate))
    return ((after >= .95 and before < .95)
            or (after >= .90 and before < .90)
            or after >= before + MIN_GAIN)


class Replay:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.expected_first = None

    def action(self, env, step, coverage):
        return next(self.actions)["target_xy"]


def evaluate(env, fork, rp, seed, condition):
    step = CONDITIONS[condition]
    xyz, matrix, prefix = initial_segment(env, fork, rp, seed, step)
    event = intervention(env, rp, xyz, matrix, prefix)
    if event is None:
        return {"seed": seed, "condition": condition, "status": "ineligible_placement"}

    def start_from_reset():
        env.reset_scene(rp.scene_for(seed))
        for sample in prefix:
            env.execute_xy(sample["target_xy"])
        np.testing.assert_allclose(env.tip_pos(), prefix[-1]["tip_xyz"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(env.block_pose()[0], prefix[-1]["block_xyz"], atol=1e-8, rtol=0)
        return event.apply(env, prefix[-1])

    started = perf_counter()
    reset = event.apply(env, prefix[-1])
    reference = run_commands(env, prefix, TerminalHoldPlanner(fork, rp))
    reference_s = perf_counter() - started
    alternate = None
    if final_floor(reference) < .95:
        other_reset = start_from_reset()
        np.testing.assert_allclose(other_reset["coverage_after"], reset["coverage_after"], atol=1e-8, rtol=0)
        alternate = run_commands(env, prefix, DirectApproachPlanner(fork, rp))
    use_alternate = choose(reference, alternate)
    predicted = alternate if use_alternate else reference
    reset_live = start_from_reset()
    np.testing.assert_allclose(reset_live["block_after"], reset["block_after"], atol=1e-8, rtol=0)
    actual = run_commands(env, prefix, Replay(predicted[step:]))
    verify_replay({"seed": seed, "trace": predicted}, {"trace": actual}, base.STEPS)
    return {"seed": seed, "condition": condition, "status": "complete", "reset": reset,
            "reference": reference, "alternate": alternate, "actual": actual,
            "selected": "direct" if use_alternate else "reference",
            "reference_s": reference_s, "total_s": perf_counter() - started}
