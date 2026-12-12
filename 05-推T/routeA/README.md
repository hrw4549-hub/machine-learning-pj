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

# Panda 3D 100 场景配对集（767000–767099，Bash 使用 $(seq 767000 767099)；PowerShell 可用 (767000..767099)）
python scripts/eval_panda.py --policy-type act_plus --checkpoint ../../weights/routeA_v3_82k_seed33_best.pt \
  --proj-mode aligned --servo-mode calibrated --exec-steps 4 \
  --seeds $(seq 767000 767099) \
  --output-json /tmp/rerun_82k_panda100.json --trace-gz /tmp/rerun_82k_panda100_traces.jsonl.gz
```

> - **关于 58k→82k 续训链路**：`v1/v2`（0→58k）由 `v1.0-datasets` 中的 `routeA_teacher_demos_800`、`routeA_teacher_wrap_recovery_400`、`routeA_dagger_round1/2` 与 `routeA_dualview_hold960` 从零训至 58k（`scripts/train_act_dualview.py`）；`v3`（58k→82k）在此基础上加载第 2/3 轮 DAgger 接管纠偏样本（`scripts/collect_dagger_round.py`）与 `Hold@95.8%` 静止刹车帧继续微调收敛。
> - **关于 50k 基线复现环境差异**：单视角 `ACT++ v2 (50k)` 原档百局成绩（`78% / 73%`）在原始 Windows PyTorch 2.6.0+cu126 / RTX 4060 环境下录得；在不同 CUDA 硬件或是否关闭 TF32 条件下，该单视角基线存在轻微数值敏感性（如 RTX 4070 Ti SUPER 开启 TF32 约 `72%/69%`、关闭 TF32 约 `81%/77%`），而 `Route A v3 (82k)` 在跨机复现中可逐局完全复现 `93% / 85%`。
> - **关于训练快照**：`checkpoints/act_dualview_routeA_v3_82k_seed33/config.json` 为原始训练机归档快照（含原机缓存路径）；闭环推理不读取其中的路径，重训时通过 `scripts/train_act_dualview.py` 命令行参数传入本地目录即可。
