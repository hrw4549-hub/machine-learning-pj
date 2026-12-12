"""Smoke check CalibratedPandaPushT reset, execute_xy, projected_rgb, and EGL dual cameras."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.panda_env import CalibratedPandaPushT, rp


def main() -> None:
    env = CalibratedPandaPushT(offscreen=True, view="dual", proj_mode="aligned", servo_mode="calibrated")
    env.reset_scene(rp.scene_for(750000))
    xy0 = env.tip_pos()[:2]
    target = xy0 + np.array([0.0, 0.015])
    env.execute_xy(target)
    err = float(np.linalg.norm(target - env.tip_pos()[:2]) * 1000.0)
    img = env.projected_rgb()
    top = env.camera("pusht_demo_top", 120, 120)
    side = env.camera("pusht_demo_side", 120, 120)
    env.close()
    print(f"Panda smoke OK: err_mm={err:.2f} proj={img.shape} top={top.shape} side={side.shape}")


if __name__ == "__main__":
    main()
