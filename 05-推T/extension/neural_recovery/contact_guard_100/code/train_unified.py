"""Distill a unified GRU, then learn one shared network's recovery conditioning."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from collect_recovery_options import TRAIN_START, make_options
from collect_single_demos import CLEAN_START
from evaluate import GROUPS, fixed_scenes
from mixture import HORIZON, SCALE, StopNet, assign_modes, inputs, rotate
from recovery_selector import excluded_seeds
from unified_gru import UnifiedGRU


def known_tests(runs):
    from types import SimpleNamespace

    excluded = excluded_seeds(runs)
    args = SimpleNamespace(split="router_test", archives=runs.parent)
    for group in GROUPS:
        excluded.update(seed for seed, _ in fixed_scenes(args, group))
    return excluded


def demos(runs, expected_hashes):
    excluded = known_tests(runs)
    output, counts, seeds = [], Counter(), set()
    clean = (CLEAN_START, CLEAN_START + 64)
    starts = {0: clean[0], **TRAIN_START}
    for path in sorted((runs / "single/demos").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        seed, boundary = row["seed"], row["boundary"]
        limit = 64 if boundary == 0 else 96
        if (row["models"] != expected_hashes or seed in excluded or seed in seeds
                or not starts[boundary] <= seed < starts[boundary] + limit):
            raise ValueError(f"Inconsistent demonstration {path}.")
        seeds.add(seed)
        if "poses" not in row:
            counts[f"{boundary}/rejected_score"] += 1
            continue
        poses, targets, coverage = (np.asarray(row[key], dtype=np.float32)
                                   for key in ("poses", "actions", "coverage"))
        n = 300 - boundary
        if (poses.shape != (n, 5) or targets.shape != (n, 2) or coverage.shape != (n,)
                or not all(np.isfinite(x).all() for x in (poses, targets, coverage))
                or (np.abs(targets) > .22301).any() or not ((coverage >= 0.) & (coverage <= 1.)).all()
                or min(coverage[-10:]) < .90):
            raise ValueError(f"Invalid demonstration {path}.")
        if boundary == 0:
            last = np.flatnonzero((np.linalg.norm(targets - poses[:, :2], axis=-1) > .002) | (coverage < .90))
            length = min(n, int(last[-1]) + 25) if len(last) else 25
        else:
            length = min(n, 90)
        age = np.arange(length)
        pair = poses[np.stack((np.maximum(age - 1, 0), age), axis=-1)]
        horizon = age[:, None] + np.arange(HORIZON)
        future = targets[np.minimum(horizon, n - 1)]
        local = SCALE * rotate(future - pair[:, 1:2, :2], -pair[:, 1:2, 4])
        ctx = np.stack((np.full(length, boundary != 0), (n - age) / 150., np.minimum(age, 40) / 40.), axis=-1)
        weights = (1. + .65 * np.exp(-age / 22.)) * (1.4 if row["floor"] >= .95 else 1.)
        counts[f"{boundary}/used"] += 1
        output.append((boundary, pair, local, horizon < n, ctx.astype(np.float32), weights.astype(np.float32)))
    return output, dict(counts), sorted(seeds)


def tensors(poses, device):
    return (torch.from_numpy(inputs(poses)).to(device),
            torch.from_numpy(StopNet.pose_features(poses[:, -1, 2:])).to(device))


def distill(model, teachers, data, dev, steps, log):
    device = data[0].device
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=1.6e-4, weight_decay=1.e-3, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2.e-5)
    start = perf_counter()
    for i in range(1, steps + 1):
        batch = torch.randint(len(data[0]), (256,), device=device)
        obs, goal = (v[batch] for v in data)
        context = torch.zeros(len(obs), 3, device=device)
        with torch.no_grad():
            action1, score1 = teachers[0](obs)
            action2, score2 = teachers[1](obs)
            score = score1 + score2
            target = (action1 + action2) * .5
            top = score.topk(3, dim=1).indices
            chosen = top[:, :, None, None].expand(-1, -1, HORIZON, 2)
        predicted, logits, _ = model(obs + .002 * torch.randn_like(obs), goal, context)
        cls = F.kl_div(logits.log_softmax(1), score.softmax(1), reduction="batchmean")
        pred_top, true_top = predicted.gather(1, chosen), target.gather(1, chosen)
        act = F.smooth_l1_loss(pred_top[:, :, :2], true_top[:, :, :2], beta=.06)
        loss = cls + 2. * act
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if i % 2000 == 0 or i == steps:
            with torch.inference_mode():
                v, g = dev
                path1, s1 = teachers[0](v)
                path2, s2 = teachers[1](v)
                pred, ls, _ = model(v, g, torch.zeros(len(v), 3, device=device))
                matched = float((ls.argmax(1) == (s1 + s2).argmax(1)).float().mean())
                inds = torch.arange(len(v), device=device)
                tgt = ((path1 + path2) * .5)[inds, (s1 + s2).argmax(1), 0]
                rmse = float((pred[inds, ls.argmax(1), 0] - tgt).square().sum(-1).mean().sqrt() * 1000 / SCALE)
            row = {"phase": "distill", "step": i, "loss": float(loss.detach()), "dev_mode_agreement": matched,
                   "dev_first_action_rmse_mm": rmse, "seconds": perf_counter() - start}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()


def recovery(model, trails, steps, log, device):
    items = [row for row in trails if row[0]]
    obs, goal = tensors(np.concatenate([row[1] for row in items]), device)
    actions, valid, contexts, weights = (
        torch.from_numpy(np.concatenate([row[column] for row in items])).to(device) for column in (2, 3, 4, 5)
    )
    short = torch.from_numpy(np.concatenate([np.full(len(row[1]), row[0] == 210) for row in items])).to(device)
    weights[short] *= weights[~short].sum() / weights[short].sum()
    model.requires_grad_(False)
    for part in (model.recovery, model.recovery_time):
        part.requires_grad_(True)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=2.e-4, weight_decay=1.e-3, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3.e-5)
    labels, weights_per_step = assign_modes(model.anchors, actions, valid)
    for i in range(1, steps + 1):
        idx = torch.multinomial(weights, 256, replacement=True)
        obs_batch, goal_batch, ctx = obs[idx], goal[idx], contexts[idx]
        target, label, time_mask = actions[idx], labels[idx], weights_per_step[idx]
        with torch.no_grad():
            base, baseline_scores, _ = model(obs_batch, goal_batch, ctx * 0)
        paths, scores, _ = model(obs_batch + .003 * torch.randn_like(obs_batch), goal_batch, ctx)
        indices = torch.arange(len(idx), device=device)
        preferred = paths[indices, label]
        error = F.smooth_l1_loss(preferred, target, beta=.08, reduction="none").mean(-1)
        imitation = (error * time_mask).sum() / time_mask.sum() + .17 * F.cross_entropy(scores, label)
        prox = F.kl_div(scores.log_softmax(1), baseline_scores.softmax(1), reduction="batchmean")
        best = baseline_scores.argmax(1)
        prox += .2 * F.smooth_l1_loss(paths[indices, best, :2], base[indices, best, :2], beta=.08)
        loss = imitation + .23 * prox
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if i % 600 == 0 or i == steps:
            row = {"phase": "recovery", "step": i, "loss": float(loss.detach()),
                   "imitation": float(imitation.detach()), "baseline_proximity": float(prox.detach())}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()


def train(args):
    torch.manual_seed(46507)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    options, hashes = make_options(args.runs)
    teachers = (options[0].model.to(device), options[0].second_model.to(device))
    model = UnifiedGRU().to(device)
    model.load_state_dict(teachers[1].state_dict(), strict=False)
    model.goal.load_state_dict(options[0].stop.state_dict())
    model.goal.requires_grad_(False)
    trails, counts, train_seeds = demos(args.runs, hashes)
    paths = args.runs / "data/windows.npz"
    with np.load(paths) as data:
        train_obs = data["obs"][data["train"]]
        dev_obs = data["obs"][~data["train"]][::4]
        original_seeds = set(data["seed"][data["train"]].tolist())
        if original_seeds.intersection(train_seeds):
            raise ValueError("New training demonstrations must use fresh seeds.")
    extra_clean = [row[1] for row in trails if row[0] == 0]
    train_data = tensors(np.concatenate([train_obs, *extra_clean]), device)
    dev = tensors(dev_obs, device)
    config = {"architecture": "unified_gru", "width": 192, "seed": 46507, "distill_steps": args.steps,
              "recovery_steps": args.recovery_steps, "counts": counts, "train_seeds": train_seeds,
              "teacher_sha256": hashes, "windows_sha256": sha256(paths.read_bytes()).hexdigest()}
    out = args.runs / "single"
    with (out / "training.jsonl").open("w", encoding="utf-8") as log:
        distill(model, teachers, train_data, dev, args.steps, log)
        torch.save({"model": model.state_dict(), "config": config}, out / "distilled.pt")
        recovery(model, trails, args.recovery_steps, log, device)
        torch.save({"model": model.state_dict(), "config": config}, out / "unified.pt")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--recovery-steps", type=int, default=2400)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train(parser.parse_args())
