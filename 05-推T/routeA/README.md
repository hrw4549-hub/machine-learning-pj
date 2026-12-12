# Route A v3 @ 82k：双视角规范化视觉推 T

> **主权重**：`routeA_v3_82k_seed33_best.pt`（见 [weights/README.md](../../weights/README.md) 与 Release `v1.0-final`，`step=82000`、`exec_steps=4`、`temporal_ensemble=False`）。策略决策端仅输入两帧双视角图像 `(2, 96, 96, 6)`（全局画布 + 目标区 `[146:366, 146:366]` 局部特写）与末端 `[0, 512]` 平面坐标，不读取显式 T 块位姿或覆盖率规则。

## 核心实测对比

| 基准集 | 方案 | `hold90` | `final_hold90` | `hold95` | `final_hold95` | `mean_final` |
|---|---|---:|---:|---:|---:|---:|
| **Panda 100**（`767000–767099`） | 50k 单视角基线 | 78% | 73% | 35% | 32% | 0.8066 |
| **Panda 100**（`auto_lift=False`） | `guard + continuation`（读状态规则） | 83% | 83% | 63% | 62% | 0.8570 |
| **Panda 100**（`auto_lift=False`） | **Route A v3 (`82k`)** | **93%** | **85%** | **79%** | **74%** | **0.9023** |
| **Panda 20**（`753000–753019`） | **Route A v3 (`82k`)** | 85% | 80% | 65% | 65% | 0.8926 |
| **2D 50**（`910000–910049`） | **Route A v3 (`82k`)** | **86%** | **86%** | 74% | 74% | **0.9029** |

典型示范视频见 [videos/README.md](../../videos/README.md) 与 Release `v1.0-final`（`routeA_v3_success_753001/753006/753018.mp4` 及 `routeA_v3_fail_753000.mp4`）。

## 验证与闭环评测命令（在当前目录执行）

```bash
python scripts/verify_delivery.py --checkpoint ../../weights/routeA_v3_82k_seed33_best.pt

export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy
python scripts/eval_2d.py --policy-type act_plus --checkpoint ../../weights/routeA_v3_82k_seed33_best.pt \
  --exec-steps 4 --seed-split test --output-dir /tmp/rerun_82k_2d --trace-gz /tmp/rerun_82k_2d/traces.jsonl.gz

python scripts/eval_panda.py --policy-type act_plus --checkpoint ../../weights/routeA_v3_82k_seed33_best.pt \
  --proj-mode aligned --servo-mode calibrated --exec-steps 4 \
  --output-json /tmp/rerun_82k_panda20.json --trace-gz /tmp/rerun_82k_panda20_traces.jsonl.gz
```

> `checkpoints/act_dualview_routeA_v3_82k_seed33/config.json` 为原始训练机归档快照（含原机缓存路径）；闭环推理不读取其中的路径，重训时通过 `scripts/train_act_dualview.py` 命令行参数传入本地目录即可。
