# AI 辅助说明、模型来源与参考文献

---

## 1. 最终交付模型来源与指纹

本交付包最终推荐最佳模型 **`ACT++ v2 (Hold@96.0% + FineTail, seed 33 @ 50k)`** 完全由本项目在本机从公开训练集（`166` 条）+ 人类纠偏（`10` 条）+ 物理规则校验生成的静止保持锚点（`2,051` 条）联合训练得到（第 `0–25k` 步完成主收敛后，从第 `25,000` 步 `last.pt` 以 `lr = 5e-5` 续训至 `50,000` 步），未使用任何第三方端到端 Push-T 策略权重初始化或替代最终交付权重：

- **视觉骨干初始化**：`ResNet-18` 主干使用 `torchvision` 官方 **`ImageNet1K_V1`** 预训练权重；`layer4` 步幅修改为 `(1, 1)` 后连同全部策略参数参与本地更新。
- **50k 交付版权重**：`act_plus_v2_hold960_50k_seed33_best.pt`（已上传至 GitHub `v1.0-final` Release，见 [weights/README.md](../../weights/README.md)，`SHA-256 = 45b9d1d4e95681460aff3f4f5346c9c8034168f02b0f31dcbe7dd888cf5635fb`）
  - 选优步数：第 **`50,000`** 步（由 2D Dev 集 `10000–10019` 选出，`Dev = 19/20`）
  - 文件大小：`175,804,686` bytes（`167.7 MB`）
  - `SHA-256`：`45b9d1d4e95681460aff3f4f5346c9c8034168f02b0f31dcbe7dd888cf5635fb`（与 [evidence/model_hashes.json](../evidence/model_hashes.json) 中原始训练产物完全一致）

---

## 2. 工程与分析工具辅助声明

在实验改进与本交付包构建过程中，自动化编程与计算辅助工具仅用于以下明确边界内的工作：
1. 读取基线工程结构与公开数据集统计分布，编写只读审计脚本定位覆盖率稀疏（`0 / 20,856`）、`valid_mask` 截断与 Sim-to-Sim 伺服滞后根因；
2. 编写与调试 `src/data.py`、`src/models/act_plus.py`、`src/panda_env.py`、训练/评测自动化脚本以及本交付包校验脚本 [verify_delivery.py](../scripts/verify_delivery.py)；
3. 汇总多随机种子实验日志、绘制矢量对比图及排版技术报告。所有策略训练、2D 闭环测试与 MuJoCo 物理仿真均在本地 RTX 4070 Ti SUPER GPU 上真实执行并保留完整逐帧轨迹，汇报指标均来自冻结测试集 `.jsonl.gz` 逐帧重算结果。

---

## 3. 参考文献与开源资产

1. Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT)*. RSS 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705).
2. Chi, C., et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*. RSS 2023. [Project & Public Push-T Dataset](https://diffusion-policy.cs.columbia.edu/).
3. *act-pusht* Reference Implementation (`53dddff`): [github.com/imwaterhuang/act-pusht](https://github.com/imwaterhuang/act-pusht).
4. HuggingFace *gym-pusht* (`0.1.6`) & *Pymunk* (`6.11.1`): 二维推 T 仿真环境与刚体碰撞引擎。
5. Todorov, E., et al. *MuJoCo: A physics engine for model-based control* (`3.2.7`) & Zhu, Y., et al. *robosuite: A Modular Simulation Framework and Benchmark for Robot Learning* (`1.5.1`).
6. PyTorch *torchvision* `ResNet-18` (`ImageNet1K_V1`): 视觉编码器预训练主干初始化。
