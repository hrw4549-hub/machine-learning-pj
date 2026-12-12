"""MuJoCo state cloning and T-block reset used by the frozen evaluation."""
from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

AFTER_STEP = 150


@dataclass(frozen=True)
class ResetBlock:
    xyz: tuple
    rotation: tuple
    offset_xy: tuple
    after_step: int = AFTER_STEP

    def apply(self, env, before):
        # Preserve the robot and clock. Remove momentum only from the free T joint.
        env.sim.forward()
        tip = env.tip_pos().copy()
        quat = Rotation.from_matrix(self.rotation).as_quat()
        joint = env.tee.joints[0]
        env.sim.data.set_joint_qpos(joint, [*self.xyz, quat[3], *quat[:3]])
        env.sim.data.set_joint_qvel(joint, np.zeros(6))
        start, stop = env.sim.model.get_joint_qvel_addr(joint)
        env.sim.data.qacc_warmstart[start:stop] = 0.
        env.sim.forward()
        xyz, rot = env.block_pose()
        assert np.allclose(xyz, self.xyz, atol=1e-12) and np.allclose(rot, self.rotation, atol=1e-12)
        assert np.allclose(env.tip_pos(), tip, rtol=0., atol=1e-12)
        for k in range(env.sim.data.ncon):
            collision = env.sim.data.contact[k]
            geom1, geom2 = collision.geom1, collision.geom2
            assert not (geom1 in env.tip_collision_ids and geom2 in env.tee_geom_ids
                        or geom2 in env.tip_collision_ids and geom1 in env.tee_geom_ids)
        return {"after_step": self.after_step, "block_before": before["block_xyz"], "block_after": xyz.tolist(),
                "rotation_after": rot.tolist(), "offset_xy": list(self.offset_xy), "tip_xyz": tip.tolist(),
                "coverage_before": before["coverage"], "coverage_after": float(env.coverage())}


class LocalPreview:
    def __init__(self, fork):
        self.fork = fork

    def sync_fork(self, env):
        # Copy the integration state and current derived quantities without stepping the live robot.
        self.fork.sim.data._data = copy(env.sim.data._data)
        self.fork.contact_substep_samples = env.contact_substep_samples
        self.fork.timestep = env.timestep
        self.fork.cur_time = env.cur_time
        self.fork.done = env.done
        live_robot, preview_robot = env.robots[0], self.fork.robots[0]
        for name, live in live_robot.part_controllers.items():
            preview = preview_robot.part_controllers[name]
            preview.__dict__.update(deepcopy(live.__dict__, {id(env.sim): self.fork.sim}))
