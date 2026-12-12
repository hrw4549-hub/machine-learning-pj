"""Evaluate dev-selected ACT++ or Diffusion Policy checkpoints on the frozen 50 2D test scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval_common import evaluate_2d_policy
from src.models.act_plus import ACTPlus, ACTPlusPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-type", choices=("act_plus", "diffusion"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--temporal-ensemble", action="store_true")
    parser.add_argument("--ensemble-k", type=float, default=0.05)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--ddim-steps", type=int, default=16)
    parser.add_argument("--seed-split", choices=("dev", "test"), default="test")
    parser.add_argument("--video-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trace-gz", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    if args.policy_type == "act_plus":
        cfg = ckpt.get("config", {})
        use_gn = bool(cfg.get("use_groupnorm", True))
        act_mode = str(cfg.get("action_mode", "delta"))
        num_enc = int(cfg.get("num_encoder_layers", 4))
        num_dec = int(cfg.get("num_decoder_layers", 4))
        num_cvae = int(cfg.get("num_cvae_layers", 4))
        dropout = float(cfg.get("dropout", 0.1))
        dual_view = bool(cfg.get("dual_view", False))
        model = ACTPlus(
            obs_horizon=2, chunk_size=16, d_model=256, nhead=8,
            num_encoder_layers=num_enc, num_decoder_layers=num_dec, num_cvae_layers=num_cvae,
            dim_feedforward=1024, latent_dim=32, dropout=dropout, pretrained=False,
            use_groupnorm=use_gn, dual_view=dual_view,
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        policy = ACTPlusPolicy(
            model, ckpt["normalization"], device=device,
            temporal_ensemble=args.temporal_ensemble,
            ensemble_k=args.ensemble_k,
            exec_steps=args.exec_steps,
            action_mode=act_mode,
        )
    else:
        from src.models.diffusion_policy import DiffusionPushTInference, DiffusionPushTPolicy

        model = DiffusionPushTPolicy(
            obs_horizon=2, pred_horizon=16, keypoint_channels=64,
            num_train_timesteps=100, num_inference_steps=args.ddim_steps,
            pretrained=False,
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        policy = DiffusionPushTInference(
            model, device=device, exec_steps=args.exec_steps, seed=int(ckpt.get("seed", 0)),
        )

    seed_file = "development_seeds.json" if args.seed_split == "dev" else "final_test_seeds.json"
    seed_path = next(
        (p for p in (ROOT.parent / "evidence" / "baseline" / seed_file, ROOT.parent / "PJ7_Task5" / "evidence" / "2d" / seed_file) if p.exists()),
        ROOT.parent / "evidence" / "baseline" / seed_file,
    )
    seeds = json.loads(seed_path.read_text(encoding="utf-8"))["seeds"]

    summary = evaluate_2d_policy(
        policy,
        seeds,
        obs_horizon=2,
        max_steps=300,
        output_dir=args.output_dir,
        trace_gz_path=args.trace_gz,
        save_video_seeds=args.video_seeds,
    )
    summary["policy_type"] = args.policy_type
    summary["checkpoint"] = str(args.checkpoint)
    summary["checkpoint_step"] = int(ckpt.get("step", -1))
    summary["seed"] = int(ckpt.get("seed", -1))
    summary["temporal_ensemble"] = args.temporal_ensemble
    summary["exec_steps"] = args.exec_steps
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
