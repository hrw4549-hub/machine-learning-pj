"""Deterministic physics contact-planning State-MPC teacher for 2D Push-T."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import gymnasium as gym
import gym_pusht  # noqa: F401
from gym_pusht.envs.pusht import pymunk_to_shapely
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union


def compute_goal_geom(raw_env):
    """Build shapely goal polygon once from the unwrapped gym_pusht env."""
    return pymunk_to_shapely(raw_env.get_goal_pose_body(raw_env.goal_pose), raw_env.block.shapes)


def compute_state_coverage(raw_env, goal_geom) -> float:
    """Compute exact geometric block/goal overlap directly from current pymunk block state."""
    bg = unary_union(pymunk_to_shapely(raw_env.block, raw_env.block.shapes))
    if bg.geom_type != "Polygon":
        bg = bg.buffer(0.1)
    return float(goal_geom.intersection(bg).area / goal_geom.area)


def _set_clean(raw_env, state5: List[float]) -> None:
    raw_env.agent.velocity = (0.0, 0.0)
    raw_env.block.velocity = (0.0, 0.0)
    raw_env.block.angular_velocity = 0.0
    raw_env._set_state(list(state5))
    raw_env.agent.velocity = (0.0, 0.0)
    raw_env.block.velocity = (0.0, 0.0)
    raw_env.block.angular_velocity = 0.0


def _wrap_path(ax: float, ay: float, bg, p_standoff: np.ndarray, step_px: float = 18.0) -> List[np.ndarray]:
    ring = bg.buffer(26.5).exterior
    rlen = float(ring.length)
    cur = np.array([ax, ay], dtype=np.float32)
    if (
        np.linalg.norm(p_standoff - cur) <= 22.0
        and not LineString([(ax, ay), (float(p_standoff[0]), float(p_standoff[1]))]).intersects(bg.buffer(17.5))
    ):
        return [p_standoff.astype(np.float32)]

    s0 = float(ring.project(Point(ax, ay)))
    s1 = float(ring.project(Point(float(p_standoff[0]), float(p_standoff[1]))))
    p_r0 = np.array([ring.interpolate(s0).x, ring.interpolate(s0).y], dtype=np.float32)
    pts: List[np.ndarray] = []
    if np.linalg.norm(p_r0 - cur) > 3.0:
        n = max(1, int(math.ceil(float(np.linalg.norm(p_r0 - cur)) / step_px)))
        for k in range(1, n + 1):
            pts.append(cur + (k / n) * (p_r0 - cur))

    df = (s1 - s0) % rlen
    db = (s0 - s1) % rlen
    arc, d = (df, 1.0) if df <= db else (db, -1.0)
    na = max(1, int(math.ceil(arc / step_px))) if arc > 3.0 else 0
    for k in range(1, na + 1):
        q = ring.interpolate((s0 + d * (k / na) * arc) % rlen)
        pts.append(np.array([q.x, q.y], dtype=np.float32))
    if not pts or np.linalg.norm(p_standoff - pts[-1]) > 2.0:
        pts.append(p_standoff.astype(np.float32))
    return pts


def _pose_cost(bx: float, by: float, ang: float, cov: float) -> float:
    dpos = math.hypot(bx - 256.0, by - 256.0)
    dang = abs((ang - math.pi / 4.0 + math.pi) % (2.0 * math.pi) - math.pi)
    return dpos + 75.0 * dang - 25.0 * cov


class StateMPCTeacher:
    """Physics contact-planning teacher solving Push-T via wrap-around + simulated push rollout."""

    def __init__(self, hold_target_cov: float = 0.968) -> None:
        self.hold_target_cov = float(hold_target_cov)
        self._base_sim = gym.make("gym_pusht/PushT-v0", obs_type="state", disable_env_checker=True)
        self._sim = self._base_sim.unwrapped
        self._sim.reset(seed=0)
        self._q_acts: List[np.ndarray] = []

    def reset(self) -> None:
        self._q_acts.clear()

    def act(self, raw_env, cov: float) -> np.ndarray:
        """Compute next board action (2,) float32 from live unwrapped gym_pusht env state."""
        ax = float(raw_env.agent.position[0])
        ay = float(raw_env.agent.position[1])
        if cov >= self.hold_target_cov:
            self._q_acts.clear()
            return np.array([ax, ay], dtype=np.float32)

        if self._q_acts:
            return self._q_acts.pop(0)

        bx = float(raw_env.block.position[0])
        by = float(raw_env.block.position[1])
        ang = float(raw_env.block.angle)
        bg = unary_union(pymunk_to_shapely(raw_env.block, raw_env.block.shapes))
        if bg.geom_type != "Polygon":
            bg = bg.buffer(0.1)
        ext = bg.exterior
        elen = float(ext.length)

        depths = (4.0, 8.0, 14.0) if cov >= 0.85 else (18.0, 32.0)
        best: Optional[Tuple[Tuple[float, float], np.ndarray, np.ndarray, np.ndarray, int]] = None

        for k in range(16):
            s = (k + 0.5) / 16.0 * elen
            pt = ext.interpolate(s)
            ptn = ext.interpolate((s + 1.5) % elen)
            tang = np.array([ptn.x - pt.x, ptn.y - pt.y], dtype=np.float32)
            tn = float(np.linalg.norm(tang))
            if tn < 1e-6:
                continue
            tang /= tn
            n_in = np.array([-tang[1], tang[0]], dtype=np.float32)
            if not bg.contains(Point(float(pt.x + 2.0 * n_in[0]), float(pt.y + 2.0 * n_in[1]))):
                n_in = -n_in
                if not bg.contains(Point(float(pt.x + 2.0 * n_in[0]), float(pt.y + 2.0 * n_in[1]))):
                    continue

            pe = np.array([pt.x, pt.y], dtype=np.float32)
            p0 = np.clip(pe - 24.0 * n_in, 24.0, 488.0)
            if bg.buffer(16.5).contains(Point(float(p0[0]), float(p0[1]))):
                continue
            p1 = np.clip(pe - 15.5 * n_in, 24.0, 488.0)
            wdist = float(np.linalg.norm(p0 - np.array([ax, ay], dtype=np.float32)))

            for depth in depths:
                p2 = np.clip(pe - (15.5 - depth) * n_in, 24.0, 488.0)
                _set_clean(self._sim, [float(p0[0]), float(p0[1]), bx, by, ang])
                n_p = 3 if depth <= 14.0 else 4
                c_s = cov
                for j in range(1, n_p + 1):
                    _, _, _, _, info_s = self._sim.step((p1 + (j / n_p) * (p2 - p1)).astype(np.float32))
                    c_s = float(info_s["coverage"])
                _, _, _, _, info_s = self._sim.step(p2.astype(np.float32))
                c_s = float(info_s["coverage"])

                sbx = float(self._sim.block.position[0])
                sby = float(self._sim.block.position[1])
                sang = float(self._sim.block.angle)
                if cov >= 0.85:
                    sc = (c_s - 0.00015 * wdist, -_pose_cost(sbx, sby, sang, c_s))
                else:
                    sc = (-(_pose_cost(sbx, sby, sang, c_s) + 0.08 * wdist), c_s)
                if best is None or sc > best[0]:
                    best = (sc, p0, p1, p2, n_p)

        if best is None:
            return np.array([ax, ay], dtype=np.float32)

        _, p0, p1, p2, n_p = best
        wpts = _wrap_path(ax, ay, bg, p0, step_px=18.0)
        wpts.append(p0.astype(np.float32))
        wpts.append(p1.astype(np.float32))
        for j in range(1, n_p + 1):
            wpts.append((p1 + (j / n_p) * (p2 - p1)).astype(np.float32))
        wpts.append(p2.astype(np.float32))
        self._q_acts = [np.clip(w, 24.0, 488.0).astype(np.float32) for w in wpts]
        return self._q_acts.pop(0)

    def close(self) -> None:
        self._base_sim.close()
