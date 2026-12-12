"""Smoke check forward/backward/inference shapes for ACTPlus and DiffusionPushTPolicy."""
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.act_plus import ACTPlus, act_plus_loss
from src.models.diffusion_policy import DiffusionPushTPolicy


def main() -> None:
    x = torch.rand(4, 2, 3, 96, 96, device="cuda")
    p = torch.rand(4, 2, 2, device="cuda")
    a = torch.rand(4, 16, 2, device="cuda") * 512.0
    m = torch.ones(4, 16, dtype=torch.bool, device="cuda")

    m1 = ACTPlus(pretrained=False).cuda()
    o1 = m1(x, p, a, m)
    l1 = act_plus_loss(o1, a, m)
    l1["loss"].backward()
    print("ACTPlus OK params:", sum(v.numel() for v in m1.parameters()), "loss:", float(l1["loss"]))

    m2 = DiffusionPushTPolicy(pretrained=False).cuda()
    l2 = m2.compute_loss(x, p * 512.0, a)
    l2.backward()
    c2 = m2.predict_action_chunk(x[:1], p[:1] * 512.0)
    print("Diffusion OK params:", sum(v.numel() for v in m2.parameters()), "loss:", float(l2), "chunk:", tuple(c2.shape))


if __name__ == "__main__":
    main()
