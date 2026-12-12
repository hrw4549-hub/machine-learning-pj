# Task 3：Lift ACT 训练与评测

本目录为 Lift 任务基于动作分块 Transformer（ACT）的训练代码、超参配置、数据划分与五种子训练汇总记录；完整结果汇总见顶层 [公共报告.pdf](../公共报告.pdf) 与 [04-Lift评测/results/2026-11-15/评测报告.md](../04-Lift评测/results/2026-11-15/评测报告.md)。

## 主要文件

| 路径 | 说明 |
|---|---|
| `configs/lift_act.json` | 固定 ACT-small 超参与随机种子配置（hidden 128、FFN 512、K=20、9 维状态 / 7 维 `OSC_POSE` 动作） |
| `src/` | `data.py`（HDF5 读取与归一化）、`model.py`（ACT 适配）、`train.py`（训练与 `z=0` 验证）、`policy.py`（推理与执行队列） |
| `scripts/` | `prepare_inputs.py`（数据准备）、`evaluate.py`（固定示范初态闭环评测）、`evaluate_randomized.py`（生成与评测随机初态）、`plot_training.py` |
| `splits/` | `train_20.txt`、`train_50.txt`、`valid.txt`、`test.txt` 划分与 `lift_ph_seed42.json` |
| `results/` | 五种子训练与闭环汇总（`seed_metrics.csv`、`paired_seed_metrics.csv`、`model_registry.csv`、`run_registry.json`） |
| `tests/` | 配置、数据与训练流水线单元测试 |
| `vendor/act/` | 精简后的官方 ACT 核心模型源码与 MIT 许可（提交 `742c753c`） |

## 环境、训练与闭环评测（全英文路径执行）

1. **环境安装**：Windows 原生环境可运行 `scripts/setup.ps1` 创建隔离 Python 3.9.21 环境（依赖见 `requirements-train.txt`、`requirements-eval.txt`），并先执行单元测试：
   ```powershell
   python -m unittest discover -s tests -v
   ```
2. **按配置训练**（`configs/lift_act.json` 默认 `steps=2000`，主实验五种子为 `--steps 10000`）：
   ```powershell
   python -m src.train --config configs/lift_act.json --split train_20 --steps 10000 --output runs/lift20_seed42
   python -m src.train --config configs/lift_act.json --split train_50 --steps 10000 --output runs/lift50_seed42
   ```
3. **官方 60 初态闭环评测**（先由原始 HDF5 生成冻结 `new_test60.txt`，再评测代表性或复训权重；其余 8 个五种子检查点及 `K` 消融所用 `baseline_train50_seed33/step_002000.pt` 见 GitHub Release `v1.0-final` 的 `lift_remaining_5seeds_weights.zip`）：
   ```powershell
   python scripts/prepare_optimization_data.py --prepare-splits
   python scripts/evaluate.py --checkpoint ../weights/lift50_seed11_step10000.pt --dataset inputs/lift_data/data/raw/low_dim_v15.hdf5 --split-file optimization/data/splits/new_test60.txt --output runs/test60_lift50
   python scripts/evaluate.py --checkpoint ../weights/lift20_seed33_step10000.pt --dataset inputs/lift_data/data/raw/low_dim_v15.hdf5 --split-file optimization/data/splits/new_test60.txt --output runs/test60_lift20
   ```
   若需用 `evaluate_randomized.py` 另行采样新随机初态，`--purpose` 可选值为 `development` 或 `sealed_holdout`：
   ```powershell
   python scripts/evaluate_randomized.py --generate --count 20 --seed 4242 --purpose sealed_holdout --output-manifest random_states/holdout20/manifest.json
   ```

> **评测指标**：20 Hz `OSC_POSE` 控制下最大 400 步，方块中心高于桌面 4 cm 并连续保持 20 步（1 s）记为成功；完成步数仅统计成功回合。演示视频索引见 [videos/](../videos/)，引用 ACT 论文 [Zhao 等，RSS 2023](https://arxiv.org/abs/2304.13705)。
