"""Long pushes used within the original contact planner."""
import numpy as np

from evaluate_escape import SETTINGS, Planner, candidates, error, pose, rotation, score


DEEP_DEPTHS = (.039, .052, .065)


LOW_COVERAGE = .83


class RecoveryPlanner(Planner):
    def propose(self, env, step, coverage, limit):
        if coverage < LOW_COVERAGE:
            xy, yaw = pose(env, self.rp)
            tip = env.tip_pos()[:2]
            goal = self.rp.tee_pieces(self.rp.CENTER, rotation(self.rp.GOAL_YAW))

            def rank(x, a, distance):
                overlap = self.rp.measured_coverage(self.rp.tee_pieces(x, rotation(a)), goal)
                return -error(self.rp, x, a, overlap) - SETTINGS["travel_weight"] * distance

            plans = candidates(self.rp, xy, yaw, tip, coverage, penetrations=DEEP_DEPTHS, rank=rank)
            plans += candidates(self.rp, xy, yaw, tip, coverage, penetrations=SETTINGS["depths_m"], rank=rank)
            now = error(self.rp, xy, yaw, coverage)
            choices = []
            for i, plan in enumerate(plans):
                if plan["push_m"] in DEEP_DEPTHS:
                    actions, valid, initial = self.long_push(env, plan, limit)
                else:
                    actions, valid, initial = self.find_targets(env, plan, limit)
                if not valid:
                    continue
                gain = now - score(self.fork, self.rp)
                final_coverage = float(self.fork.coverage())
                if gain < SETTINGS["min_gain_m"] and final_coverage < SETTINGS["target_coverage"]:
                    continue
                end_tip = self.fork.tip_pos()[:2]
                backtrack = self.previous_tip is not None and np.linalg.norm(end_tip - self.previous_tip) < .009 and np.linalg.norm(end_tip - tip) > .009
                quality = gain / np.sqrt(len(actions)) - (.001 if backtrack else 0.)
                choices.append(((final_coverage >= SETTINGS["target_coverage"], quality, -i), actions, gain, plan, initial))
            if choices:
                _, actions, gain, plan, self.expected_first = max(choices, key=lambda x: x[0])
                self.pending.extend(actions)
                self.previous_tip = tip.copy()
                self.unproductive = 0
                self.decisions.append({"choice": "deep_push" if plan["push_m"] in DEEP_DEPTHS else "push",
                                       "coverage": coverage, "gain": gain, "depth": plan["push_m"],
                                       "step": step, "actions": len(actions)})
                return
        super().propose(env, step, coverage, limit)

    def long_push(self, env, plan, limit):
        self.sync(env)
        fork = self.fork
        start = fork.block_pose()[0][:2]
        before_contact = fork.contact_substep_samples
        actions = []
        first = None

        def advance(target):
            nonlocal first
            actions.append(fork.execute_xy(target))
            if first is None:
                first = (*fork.tip_pos(), *fork.block_pose()[0], float(fork.coverage()))

        for waypoint in plan["waypoints"]:
            while np.linalg.norm(fork.tip_pos()[:2] - waypoint) > .0045:
                if len(actions) >= min(SETTINGS["approach_budget"], limit - 1):
                    return actions, False, None
                advance(waypoint)
            if np.linalg.norm(fork.block_pose()[0][:2] - start) > .012:
                return actions, False, None
        i = len(actions)
        tip = fork.tip_pos()[:2].copy()
        destination = np.asarray(plan["end_xy"])
        # Gradual advance preserves contact and allows early stop in the goal.
        increment = min(1., .012 / max(float(np.linalg.norm(destination - tip)), 1e-8))
        for fraction in np.minimum(1., np.arange(1, 9) * increment)[:limit - i]:
            advance(tip + fraction * (destination - tip))
            if float(fork.coverage()) >= SETTINGS["target_coverage"]:
                break
        if fork.contact_substep_samples <= before_contact:
            return actions, False, None
        hold = fork.tip_pos()[:2].copy()
        for _ in range(min(SETTINGS["settle_steps"], limit - len(actions))):
            advance(hold)
        return actions, True, first
