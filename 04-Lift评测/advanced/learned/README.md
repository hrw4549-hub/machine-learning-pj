# 扩展一（阶段二）：双臂三物体 State-ACT 神经策略

本目录收录双臂三长方体随机朝向搬运（A→B→A）从偏航对齐脚本转化为状态输入动作分块神经策略（State-ACT）的训练、评测代码与产物。

## 主要文件

- `collect.py`：基于偏航对齐 OSC 专家采集 39 维状态—动作示范。
- `act.py` / `train_grasp.py`：State-ACT 模型定义与训练脚本（训练保留 24 条双臂示范 `855000–855023` 与 24 条单臂示范，共 49,032 样本切片，更新 6,500 步）。
- `evaluate_grasp.py` / `summarize_grasp.py`：闭环评测与结果汇总脚本。
- `act/step_006500.pt`：State-ACT 最终权重（1.78 MB，SHA-256 `3b6c52a9ac43a0878c991ef288fc3796c6b5bb62122d74ee042ce18b41b239fd`）。
- `results/learned_dual_0..2.json` & `results/script_dual_0..2.json`：独立 30 初态（`855200–855229`）配对结果，State-ACT 与脚本专家均完成 **30/30 局（90/90 件）**，90 件物体平均放置误差 **7.02 mm**（中位 7.06 mm，最大 14.65 mm；脚本均值 2.88 mm，最大 4.11 mm）。
