# 扩展二：推 T 第 150 步重摆恢复与多时点换推点神经策略

本目录收录报告第 3.5 / 4.5 节对应的推 T 抗重摆扰动恢复与换推点接触修正代码、轻量级模型权重及配对评测清单。

## 核心代码说明

- `mixture.py` / `alternatives.py` / `train.py`：T 块局部坐标系 24 运动原型聚簇、残差 MLP 与两层 GRU 训练，以及三层 64 维 `StopNet` 停推网络。
- `recovery_blend.py` / `train_recovery_blend.py` / `replay_weighted.py`：重摆后前 20 步等权集成与第 20 步起三档学习动态加权（`WEIGHTS=(0.5, 0.2, 0.8)`）闭环回放入口。
- `finish_head.py` / `rescue_head.py`：多时点换推点（第 22/34/46 步）收益与风险过滤网络。
- `simulator/`：内嵌轻量级 Panda 3D 推 T 物理与重摆仿真器底座（`code/run_precision.py`、`code/simulation_state.py`、`code/protocol.py`、`code/disturbance_portfolio.py` 等）；脚本 `--simulator` 与 `--simulator-package` 参数均已默认指向本地 `./simulator`。

## 权重清单与 SHA-256

| 权重文件 | 大小 | SHA-256 |
| :--- | ---: | :--- |
| `weights/mlp_mixture_step_012000.pt` | 2.07 MB | `03b0e2fe757bb07c448f2370e86dfef9dd7afe454b7692d870dfc1edd09410a0` |
| `weights/gru_mixture_step_012000.pt` | 3.47 MB | `f6224cdd32d8fa0b7b05ee230ba3a51adf2f434c169db8551e02fa56cbb1737d` |
| `weights/directional_step_007000.pt` | 1.64 MB | `d1d9f33dccd0fe9b85986e56d61b739a1165b1c5fd1c7108f46e6e8b71e77773` |
| `weights/stop.pt` | 0.04 MB | `945efc9bfaea9133f71fea9e7b0f7d6a86f3fa1e7e0a6c46a48482c81e754294` |
| `weights/blend_head.pt` | 0.01 MB | `2fe331eace63a28a79b1e41e6b9e291db703ec1b734f67ecdf48290e0e3b3eda` |

## 配对评测记录（`results/`）

- `paired_route_a.json`：Panda 3D 第 150 步重摆 100 局配对对照（50 局选自 `899200–899264`、50 局选自 `877200–877266`，对应报告表 9）：Route A 82k 终态 90%/95% 为 `49% / 27%`（末步均值 `79.26%`），状态等权集成为 `61% / 38%`（`82.80%`），状态学习加权为 **`67% / 43%`（`84.11%`）**。
- `blend_paired.json` & `blend_confirmation.json`：两档重摆子集与学习加权配对逐种子明细。
