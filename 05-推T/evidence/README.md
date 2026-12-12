# 实验证据索引 (`evidence/`)

| 目录或文件 | 内容说明 |
| :--- | :--- |
| `audit_report.json` | 由 [../scripts/verify_delivery.py](../scripts/verify_delivery.py) 生成的独立只读审计回执（核验全部 2D/Panda 轨迹重算、权重 SHA-256、图像与视频完整性） |
| `model_hashes.json` | `ACT++ v2 (Hold@96.0% + FineTail)` 三颗 25k 种子（`seed 11 / 22 / 33`）及交付最佳版 `seed 33 @ 50k` 的文件字节数与 SHA-256 哈希 |
| `sim2sim_diagnostics.json` | Panda 3D 视觉投影像素误差与四组 OSC 伺服增益下的跟踪误差/响应率定量诊断数据 |
| `2d/` | `7` 套冻结 50 场景（`910000–910049`）2D 评测汇总 `summary.json` 与逐帧压缩轨迹 `traces.jsonl.gz`（含交付最佳版 `seed33 @ 50k`、`25k` 三种子、对照组与 25k `Diffusion` 参考） |
| `panda/` | `9` 套冻结 20 场景（`753000–753019`, `auto_lift=False`）Panda 评测汇总 `.json` 与逐帧压缩轨迹 `.jsonl.gz`（含交付最佳版 `seed33 @ 50k`、`25k` 三种子 Full Sim2Sim、`seed 11` 三阶消融与各对照组） |
| `training/` | `seed 11 / 22 / 33`（`25k`）以及 `seed33_50k`（`25k -> 50k`）的训练配置 `config.json`、归一化参数 `normalization.json`、Dev 选优记录 `selection.json` 与训练过程曲线 `train_metrics.csv` |
