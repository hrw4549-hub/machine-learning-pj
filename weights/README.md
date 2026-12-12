# 模型权重说明

本目录存放**主线结果对应的代表性权重**，扩展一（`State-ACT`）与扩展二（`MLP+GRU+StopNet+Blend`）的轻量级权重分别随对应代码目录存放，50k 单视角基线权重（167.66 MB）另上传于 GitHub `v1.0-final` Release 以控制提交压缩包体积。

## 文件清单

| 文件 | 任务 | 对应结果 | 大小 | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `routeA_v3_82k_seed33_best.pt` | 推 T（Panda 3D） | 100 场景 hold90 93%、final_hold90 85%、hold95 79%、final_hold95 74%（公共报告表 7 与 4.3 节） | 254 MB | `6e82f8c96862f6596002e20b66612a4767acffe3a1f2aaaf4835a18193ca0b55` |
| `lift20_seed33_step10000.pt` | Lift（20 demos） | 5 种子（11/22/33/44/55）代表性权重之一（五种子均值成功率 0.950、步数 65.60，公共报告表 3） | 48 MB | `0f7f1334f23983c79ade6021a8661e65fc84af7ce5ede2bdde7510de90cb93e1` |
| `lift50_seed11_step10000.pt` | Lift（50 demos） | 5 种子（11/22/33/44/55）代表性权重之一（五种子均值成功率 0.950、步数 63.79，公共报告表 3） | 48 MB | `b0235ae116c7ae9663cce88941881841b29fb876237971c6da1ad3db4a74eef6` |
| `act_plus_v2_hold960_50k_seed33_best.pt`（Release 下载） | 推 T 50k 单视角 / 规则线 | Panda 100 单视角基线 78%/73%、2D 72%/68%（公共报告表 5–7 与 50k 规则线依赖） | 168 MB | `45b9d1d4e95681460aff3f4f5346c9c8034168f02b0f31dcbe7dd888cf5635fb` |
| `04-Lift评测/advanced/learned/act/step_006500.pt` (Release) | 扩展一（State-ACT） | 双臂三长方体独立 30 初态 `855200–855229` 达成 30/30（90/90 件，均值误差 7.02 mm） | 1.78 MB | `3b6c52a9ac43a0878c991ef288fc3796c6b5bb62122d74ee042ce18b41b239fd` |
| `05-推T/extension/neural_recovery/weights/*` (Release) | 扩展二（重摆集成） | `mlp_mixture` (2.07 MB) + `gru_mixture` (3.47 MB) + `directional` (1.64 MB) + `stop` (0.04 MB) + `blend_head` (0.01 MB) | 7.23 MB | 见对应目录 `README.md` |

## 说明

- **推 T Route A v3**：`routeA_v3_82k_seed33_best.pt` 策略决策端仅输入规范化双视角图像与末端坐标（不使用显式状态向量或覆盖率规则），推理时 `exec_steps = 4`、`temporal_ensemble = False`；配置与归一化参数见 `05-推T/routeA/checkpoints/act_dualview_routeA_v3_82k_seed33/`。
- **Lift**：Lift 的 20/50 对比是 5 个训练种子（11/22/33/44/55）的均值；这里各保留一个代表性 10,000 步检查点（20 demos 用 seed 33，50 demos 用 seed 11）。执行长度 `K` 消融（公共报告表 4）另使用 50 demos seed 33 的 2,000 步检查点于 `valid20` 完成。加载方式见 `03-ACT/scripts/evaluate.py`。
- **扩展抓取与扩展推 T**：`04-Lift评测/advanced/` 包含阶段一脚本（`evaluate_pick.py`、`evaluate_orientation.py`）与阶段二 `State-ACT`（`learned/`）；`05-推T/extension/neural_recovery/` 包含第 150 步重摆 `MLP+GRU+StopNet+Blend` 完整权重与评测入口。

## 校验

```powershell
Get-FileHash -Algorithm SHA256 .\routeA_v3_82k_seed33_best.pt
Get-FileHash -Algorithm SHA256 .\lift20_seed33_step10000.pt
Get-FileHash -Algorithm SHA256 .\lift50_seed11_step10000.pt
```

## 模型来源与上游依赖版本

- **自研与本地训练来源**：`ACT++ v2 (50k)` 与 `Route A v3 (82k)` 均在本机从头/按阶段续训得到，不使用任何第三方端到端 Push-T 策略权重初始化或替代最终交付模型；其中 `ResNet-18` 视觉主干使用 `torchvision` 官方 `ImageNet1K_V1` 预训练权重初始化后全网络参与更新。
- **核心上游框架与环境版本**：
  - ACT（Zhao et al., RSS 2023, [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)，固定上游提交 `742c753c0d4a5d87076c8f69e5628c79a8cc5488`）
  - Diffusion Policy & 公开 Push-T 数据集（Chi et al., RSS 2023）；`act-pusht` 参考实现（`53dddff`）
  - 仿真与物理引擎：`gym-pusht`（`0.1.6`）、`Pymunk`（`6.11.1`）、`robosuite`（`1.5.1`）、`MuJoCo`（`3.2.7`）

## 大小提示与线上备份（GitHub Release）

本提交包已随对应目录附带全部轻量权重及主线代表性权重；若需通过 GitHub 仓库线上拉取或校验，可从 Release 页面下载全部 `.pt` 权重与视频打包文件（Git 仓库主分支已按 `.gitignore` 规则过滤大体积 `.pt` 文件）：

- **GitHub 仓库主页**：[https://github.com/hrw4549-hub/machine-learning-pj](https://github.com/hrw4549-hub/machine-learning-pj)
- **Release 下载地址（`v1.0-final`）**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final)
- **扩展神经网络权重打包（`extension_neural_weights.zip`，16.55 MB）**：包含上述 `State-ACT`（`step_006500.pt`、`config.json`）、扩展二 `neural_recovery/` 全部 5 个 `.pt` 权重以及 `contact_guard_100/` 权重与 `windows.npz`，SHA-256 `9c3f99711ceddad19ca384cd19aaa02c8e609f6fea0dff821830155f48b1f04c`，按内部路径映射解压至 `04-Lift评测/` 与 `05-推T/` 对应目录即可使用。
- **其余 8 个 Lift 五种子检查点打包（`lift_remaining_5seeds_weights.zip`，356.65 MB）**：包含 `train_20`（seed 11/22/44/55）与 `train_50`（seed 22/33/44/55，其中 `baseline_train50_seed33/step_002000.pt` 同时为 `K=1/5/10` 消融检查点）共 8 个检查点，SHA-256 `b74dae473d9f280788c186c1c310ae5eb4a85491c01b2fd985c265ec3e2f7f45`，下载后配合上述 2 个代表性权重即可凑齐全部 10 个 Lift 五种子模型。
