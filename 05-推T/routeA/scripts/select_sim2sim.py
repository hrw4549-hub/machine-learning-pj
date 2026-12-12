"""Select best Dual-View ACT++ checkpoint strictly from 2D Dev + Panda Dev metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/mnt/project/PJ7_Task5_Improved/runs/act_dualview_routeA_seed33"),
    )
    parser.add_argument("--include-r0", action="store_true")
    args = parser.parse_args()

    root = Path("/mnt/project/PJ7_Task5_Improved")
    r0_dir = root / "runs" / "act_dualview_routeA_r0_seed33"
    r1_dir = args.run_dir.resolve()
    pdev_dir = r1_dir / "panda_dev"

    sel_r1 = json.loads((r1_dir / "selection.json").read_text(encoding="utf-8"))
    cand_defs = []
    dev2d_by_tag = {}

    if args.include_r0 and (pdev_dir / "r0_030000.json").is_file():
        sel_r0 = json.loads((r0_dir / "selection.json").read_text(encoding="utf-8"))
        for c in sel_r0["candidates"]:
            if int(c["step"]) == 30000:
                dev2d_by_tag["r0_030000"] = c["dev_summary"]
                cand_defs.append(("r0_030000", 30000, r0_dir / "best.pt"))

    for c in sel_r1["candidates"]:
        st = int(c["step"])
        tag = f"{st:06d}"
        if (pdev_dir / f"{tag}.json").is_file():
            dev2d_by_tag[tag] = c["dev_summary"]
            cand_defs.append((tag, st, r1_dir / f"step_{st:06d}.pt"))

    if not cand_defs:
        raise RuntimeError(f"No matching panda_dev candidate JSONs found in {pdev_dir}")

    candidates = []
    best_key = None
    best_entry = None
    for tag, step, ckpt_path in cand_defs:
        pdev = json.loads((pdev_dir / f"{tag}.json").read_text(encoding="utf-8"))
        d2 = dev2d_by_tag[tag]
        key = (
            float(pdev["final_hold90_successes"]) + float(pdev["final_hold95_successes"]) + 0.5 * float(d2["final_hold95_successes"]),
            int(pdev["hold95_successes"]),
            int(pdev["hold90_successes"]),
            int(d2["hold90_successes"]),
            float(pdev["mean_final_coverage"]),
            -int(step),
        )
        entry = {
            "tag": tag,
            "step": step,
            "checkpoint": str(ckpt_path),
            "score_key": list(key),
            "panda_dev": pdev,
            "dev_2d": d2,
        }
        candidates.append(entry)
        if best_key is None or key > best_key:
            best_key = key
            best_entry = entry

    shutil.copyfile(Path(best_entry["checkpoint"]), r1_dir / "best_sim2sim.pt")
    out_sel = {
        "best_tag": best_entry["tag"],
        "best_sim2sim_step": best_entry["step"],
        "best_checkpoint": best_entry["checkpoint"],
        "best_2d_dev_step": sel_r1["best_step"],
        "best_score_key": list(best_key),
        "candidates": candidates,
    }
    (pdev_dir / "selection_sim2sim.json").write_text(json.dumps(out_sel, indent=2), encoding="utf-8")
    print("SELECTED_ROUTEA_SIM2SIM", best_entry["tag"], "step=", best_entry["step"], "key=", best_key, flush=True)


if __name__ == "__main__":
    main()
