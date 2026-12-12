# PJ7 机器人模仿学习（Lift、推 T 与扩展抓取）

本仓库为复旦大学机器学习课程 PJ7 期末项目完整代码、实验证据与文档仓库，涵盖环境配置（`01-环境/`）、Lift 数据构建（`02-Lift数据/`）、ACT 策略训练（`03-ACT/`）、Lift 闭环评测与扩展抓取（`04-Lift评测/`）、推 T Sim-to-Sim 与双视角 Route A 策略（`05-推T/`），以及终版实验报告与答辩材料。

- **仓库主页**：[https://github.com/hrw4549-hub/machine-learning-pj](https://github.com/hrw4549-hub/machine-learning-pj)
- **模型权重与演示视频 Release**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final)
- **完整数据集 Release**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets)

> **大文件约定**：受 GitHub 单文件 100 MB 与 Git LFS 免费流量/容量限制，原始/处理后的 `.hdf5`、`.npy`、`.pt` 与 `.mp4` 文件不直接存入 Git 提交历史；**主线代表性权重、50k 单视角基线、扩展神经网络权重包（`extension_neural_weights.zip`）与 9 段演示视频**发布于 [`v1.0-final`](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final)，**全部 10 组完整训练与评测数据集**发布于 [`v1.0-datasets`](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets)。各自目录（[`02-Lift数据/data/`](02-Lift数据/data/README.md)、[`05-推T/data/`](05-推T/data/README.md)、[`05-推T/routeA/data/`](05-推T/routeA/data/README.md)）均提供直链与 SHA-256 校验，亦可使用 [`scripts/download_datasets.py`](scripts/download_datasets.py) 一键拉取并还原到对应目录。

---

## 仓库目录结构

| 目录 / 文件 | 内容说明 | 对应模块文档 |
| :--- | :--- | :--- |
| [`公共报告.pdf`](公共报告.pdf) / `.tex` | 期末公共实验报告（30 页 PDF 与 LaTeX 源码） | — |
| [`PJ7_答辩PPT.pptx`](PJ7_答辩PPT.pptx) / [`PJ7_讲稿_7min.md`](PJ7_讲稿_7min.md) | 13 页期末答辩演示文稿与 7 分钟讲稿 | — |
| `01-环境/` | Windows / Ubuntu (WSL) 一键安装脚本、依赖锁文件与 MuJoCo / robosuite / ACT 闭环自检 | [`01-环境/README.md`](01-环境/README.md) |
| `02-Lift数据/` | Lift 双视角图像数据构建脚本、`train_20` / `train_50` / `valid` / `test` 划分、报告与数据集入口（`data/`） | [`02-Lift数据/README.md`](02-Lift数据/README.md) · [`02-Lift数据/data/README.md`](02-Lift数据/data/README.md) |
| `03-ACT/` | Lift ACT 数据加载、归一化、多种子训练代码（20 / 50 条示范）与五种子训练记录 | [`03-ACT/README.md`](03-ACT/README.md) |
| `04-Lift评测/` | Lift 固定 60 初态闭环评测、执行长度 `K` 消融、失败归因及扩展一双臂抓取（阶段一脚本与阶段二 `State-ACT`，`advanced/learned/`） | [`04-Lift评测/README.md`](04-Lift评测/README.md) · [`04-Lift评测/advanced/learned/README.md`](04-Lift评测/advanced/learned/README.md) |
| `05-推T/` | 推 T 基础仿真（`source/`）、ACT++ v2 缓存与数据（`data/`）、扩展对照（`extension/`，含重摆学习加权与换推点 `neural_recovery/`）与 Route A 双视角 82k（`routeA/`） | [`05-推T/data/README.md`](05-推T/data/README.md) · [`05-推T/routeA/README.md`](05-推T/routeA/README.md) · [`05-推T/extension/neural_recovery/README.md`](05-推T/extension/neural_recovery/README.md) |
| `scripts/` | 跨平台数据集一键拉取、SHA-256 校验与按模块还原脚本 | [`scripts/download_datasets.py`](scripts/download_datasets.py) |
| `figures/` | 实验报告与答辩 PPT 使用的全部高清实验图表与结构示意图 | — |
| `weights/` | 主线与扩展 `.pt` 权重说明与 SHA-256 校验清单（文件本体见 Release） | [`weights/README.md`](weights/README.md) |
| `videos/` | 9 段闭环仿真录像索引与指标口径说明（`PJ7_demo_videos.zip` 见 Release） | [`videos/README.md`](videos/README.md) |

---

## 核心实验结果摘要

- **Lift（抓取与持续抬升）**：在 60 个固定测试初态上，20 条示范与 50 条示范 5 种子模型的成功率均值均为 **0.950**（标准差 0.033 / 0.031），成功回合平均完成步数分别为 **65.60** 与 **63.79**；执行长度对照（50 条示范，种子 33，关闭时间集成）中，`K=5` 完成 **20/20** 回合且平均步数最低（**58.20** 步）。
- **推 T（Route A v3 双视角闭环策略 @ 82k）**：在关闭自动抬臂（`auto_lift=False`）的 Panda 3D 100 个独立配对场景（`767000–767099`）上，策略决策端仅输入规范化双视角图像与末端坐标（不使用显式状态向量或覆盖率规则），取得过程 90% 达标率 **93%**、末 10 步持续保持率 **85%**，显著优于 50k 单视角基线（78% / 73%）；平均末步覆盖率达 **0.9023**，末端平均跟踪误差压低至 **1.35 mm**。
- **扩展一（双臂三物体交替搬运）**：基于物体偏航角对齐腕部夹爪后，阶段一脚本完成率由 **6/30** 提升至 **30/30**（90/90 件）；阶段二将其转化为状态输入动作分块神经策略（`State-ACT`），在独立 30 初态（`855200–855229`）上复现 **30/30**（90/90 件），平均放置误差 **7.02 mm**。
- **扩展二（推 T 第 150 步重摆恢复与换推点）**：融合 24 种局部运动原型的残差 `MLP+GRU` 学习加权集成在第 150 步重摆 100 局配对场景取得 90%/95% 终态 **67% / 43%**（高于 Route A 82k 的 49% / 27%）；另行采样 100 局新初态验证第 22/34/46 步多时点换推点，剩 150 步时将 90% 终态由同集基线 **73%** 提升至 **75%**。

---

## Release 模型权重与 SHA-256 校验（`v1.0-final`）

请从 [`v1.0-final` Release](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final) 下载对应权重及 `PJ7_demo_videos.zip`：

| 文件名 | 大小 | SHA-256 | 说明 |
| :--- | :---: | :--- | :--- |
| `routeA_v3_82k_seed33_best.pt` | 254.09 MB | `6e82f8c96862f6596002e20b66612a4767acffe3a1f2aaaf4835a18193ca0b55` | 推 T Route A v3 双视角最优权重（82k，100 场景 `hold90=93%` / `final_hold90=85%`） |
| `act_plus_v2_hold960_50k_seed33_best.pt` | 167.66 MB | `45b9d1d4e95681460aff3f4f5346c9c8034168f02b0f31dcbe7dd888cf5635fb` | 推 T 50k 单视角基线与规则对照权重（Panda 100 场景 `78%/73%`） |
| `lift20_seed33_step10000.pt` | 48.14 MB | `0f7f1334f23983c79ade6021a8661e65fc84af7ce5ede2bdde7510de90cb93e1` | Lift 20 条示范 5 种子代表性最优权重之一 |
| `lift50_seed11_step10000.pt` | 48.14 MB | `b0235ae116c7ae9663cce88941881841b29fb876237971c6da1ad3db4a74eef6` | Lift 50 条示范 5 种子代表性最优权重之一 |
| `extension_neural_weights.zip` | 8.29 MB | `9bee8a15c277778d0b2417b079e25b3e041492d95f537b7cf036c0048df6aba2` | 扩展一 `State-ACT`（`step_006500.pt`）与扩展二重摆集成 5 个 `.pt` 权重打包 |

---

## Release 完整数据集（`v1.0-datasets`）

全部 10 组数据集（压缩上传合计约 **1.61 GB**，解压还原约 **16.99 GB**）发布于 [`v1.0-datasets` Release](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets)。在仓库根目录运行下面命令即可自动下载、校验 SHA-256 并还原到各自对应目录：

```bash
# 下载并还原全部数据集（或分别指定 --group lift / pusht / routeA）
python scripts/download_datasets.py --group all
```

| 模块 | 资产包（Release） | 上传 / 解压大小 | 目标目录 | 详细索引 |
| :--- | :--- | :---: | :--- | :--- |
| Lift | `low_dim_v15.hdf5`、`lift_ph_image128_90demos.hdf5` | 159.66 MB / 159.66 MB | `02-Lift数据/data/` | [`02-Lift数据/data/README.md`](02-Lift数据/data/README.md) |
| 推 T 基础与缓存 | `pusht.zip`、`pusht_human_corrections.zip`、`pusht_act_plus_caches.zip` | 35.84 MB / 41.74 MB | `05-推T/data/` | [`05-推T/data/README.md`](05-推T/data/README.md) |
| Route A 双视角（5 组） | `routeA_dualview_hold960.zip`、`routeA_dagger_round1_300.zip`、`routeA_dagger_round2_250.zip`、`routeA_teacher_wrap_recovery_400.zip`、`routeA_teacher_demos_800.zip` | 1.41 GB / 16.80 GB | `05-推T/routeA/data/` | [`05-推T/routeA/data/README.md`](05-推T/routeA/data/README.md) |

> **运行路径提醒**：MuJoCo 与 robosuite 运行路径应全部使用纯英文字符，避免中文目录名导致底层原生库加载异常。在本地复现 `04-Lift评测/` 或 `05-推T/` 时，建议将对应模块复制到纯英文路径下执行。

---

## 小组成员与分工

| 成员 | 学号 | 核心负责模块 | 对应目录 |
| :--- | :--- | :--- | :--- |
| 杨明煜 | `24300720104` | 环境验证与推 T 策略优化 | `01-环境/`、`05-推T/`、`05-推T/routeA/` |
| 王瀚墨 | `24300720176` | Lift 示范数据构建与划分 | `02-Lift数据/`、`03-ACT/splits/` |
| 缪鹏 | `24300720135` | Lift ACT 训练与多种子权重 | `03-ACT/`、`weights/`（`lift*.pt`） |
| 王浩然 | `24300720119` | Lift 闭环评测与扩展对照实验 | `04-Lift评测/`、`05-推T/extension/` |
| 李思博 | `24300720212` | 推 T 基础仿真与基线适配 | `05-推T/source/`、`05-推T/evidence/baseline/` |
| 段蕴芳 | `24300720230` | 实验汇总、质检与报告/PPT 整合 | `公共报告.*`、`PJ7_答辩PPT.pptx`、`figures/`、`videos/` |

### 具体分工说明

- **杨明煜（`24300720104`）—— 环境搭建与闭环验证；推 T 策略优化（ACT++ v2、Sim-to-Sim 校准与 Route A 双视角 82k）**
  1. **实验环境搭建与闭环验证**：编写 Windows 与 Ubuntu 一键安装脚本、依赖锁文件及环境/ACT 闭环验证脚本，完成 MuJoCo 3.2.7 与 robosuite 1.5.1 下的相机渲染（`agentview`、`robot0_eye_in_hand`）、`OSC_POSE` 控制链路、回合重置及中文路径兼容排查，输出带双相机截图的验证报告模板。
  2. **推 T Sim-to-Sim 对齐与 `ACT++ v2` 优化**：定位原 Panda 3D 推 T 存在视觉投影偏移与底层 OSC 追踪滞后（原 20 Hz / kp=280 追踪误差 9.64 mm）问题，完成规范化投影对齐与 OSC 伺服校准（50 Hz / kp=1000、阻尼比 0.95、前馈 0.40，误差降至 0.61 mm），并引入 `6×6` 空间高密度 `SpatialResNet18`、2 帧观测、4 层 Pre-LN 解码器、静止保持监督（`Hold@96.0%`）与 `FineTail` 尾段重采样，同时开展同预算 `Diffusion Policy` 跨架构对比验证。
  3. **规范化双视角 `Route A v3 (82k)`**：进一步设计“全局画布 + 目标区裁剪”双路 `96×96×6` 规范化视觉输入架构与 Handoff-DAgger 迭代蒸馏流程，在关闭自动抬臂的 Panda 3D 100 独立配对场景上取得过程 90% 达标率 **93%**（对比 50k 基线 78%）、末 10 步持续保持率 **85%**（对比 73%），平均末步覆盖率首次突破 **0.9023**，末端追踪误差压低至 **1.35 mm**。

- **王瀚墨（`24300720176`）—— Lift 示范数据构建与划分**
  1. **原始轨迹筛选与图像渲染**：基于 robomimic 官方 Lift 数据集（`low_dim_v15`），提取并渲染双视角 `128×128` RGB 图像示范数据（共 90 条示范轨迹、4,337 个控制步），统一状态（7 维关节位置 + 2 维夹爪）与 7 维 `OSC_POSE` 动作尺度。
  2. **数据划分与子集构造**：构造互不重叠的 `train_50`、包含于其中的 `train_20` 子集、20 条验证集 `valid` 及 20 条保留测试集 `test`，并整理固定评测初态种子集合 `lift_ph_seed42.json`，保障后续 20 条与 50 条示范对比实验的严格配对性与可复现性。

- **缪鹏（`24300720135`）—— Lift ACT 训练与多种子权重**
  1. **训练流程与网络配置**：实现 Lift 任务 ACT 策略的数据加载、基于训练子集的均值/标准差归一化、变长轨迹尾部填充掩码（`is_pad`）、CVAE 潜变量后验建模（32 维）与有效动作 `L1 + 10·KL` 训练目标。
  2. **多种子训练与参数管理**：围绕 `train_20` 与 `train_50` 两组规模分别使用 5 个固定随机种子（11/22/33/44/55）完成训练与验证集（`z=0`）选模，保存多轮检查点与代表性权重（`lift20_seed33_step10000.pt`、`lift50_seed11_step10000.pt`）并梳理训练超参与收敛曲线记录。

- **王浩然（`24300720119`）—— Lift 闭环评测与扩展对照实验**
  1. **Lift 闭环复验与执行长度消融**：搭建固定 60 初态五种子评测流程（每组 300 回合），汇总验证 20/50 示范均达到 **0.950** 平均成功率（平均步数 **65.60** vs **63.79**）；固定 50 条示范种子 33 的 2,000 步权重在 `valid20` 上关闭时间集成开展 `K=1/5/10` 执行长度对照，验证 `K=5` 完成 **20/20** 且平均步数最低（**58.20** 步），并完成超时与短暂抬升未保持等失败轨迹归因与视频渲染。
  2. **扩展抓取偏航对齐与 State-ACT 神经策略（扩展一）**：在双臂三长方体（A→B→A，位置扰动 `±10 mm`、随机偏航）任务中开展固定腕部与按偏航对齐腕部的配对对照，将整局完成率从 **6/30** 提升至 **30/30**（物体从 53/90 提升至 **90/90**，偏航夹角超过 60° 子集从 0/31 提升至 **31/31**）；进一步基于对齐示范训练 39 维状态输入 `State-ACT` 策略，在独立 30 初态（`855200–855229`）取得 **30/30 局（90/90 件）**成功，平均放置误差 **7.02 mm**。
  3. **推 T 状态规则、标签清洗与重摆恢复扩展（扩展二）**：评估近目标几何短推与达标保护（`guard`）、停滞续行（`continuation`）在 Panda 100 场景下的效果（终态 90 由 73/100 提升至 83/100），并对 264 条短推分支开展标签质量审计（隔离 48 条可疑正例，占比 60%）；进一步完成第 150 步重摆 100 局下的 `MLP+GRU` 24 运动原型学习加权集成恢复（终态 90%/95% 达 **67% / 43%**，显著优于 Route A 82k 的 49% / 27%）以及另采 100 局多时点换推点（第 22/34/46 步）在 150/90 步预算下的权衡复验（剩 150 步 90% 终态 **73% → 75%**）。

- **李思博（`24300720212`）—— 推 T 基础仿真与基线适配**
  1. **2D/3D 推 T 物理与基准适配**：搭建并整理 Panda 3D 推 T 底层仿真环境与机器人控制接口，打通 2D（`gym-pusht`）与 3D 推 T 的基础观测构造、回合重置及覆盖率评价脚本。
  2. **ACT 基线建立与冻结测试集配置**：复现原始单帧 ACT 推 T 基线模型（2D 50 场景与 Panda 20 场景），固化 2D 50 冻结测试集（`910000–910049`）与 Panda 20 冻结测试集（`753000–753019`）及基准种子摘要，为后续 `ACT++ v2` 与 `Route A` 演进提供统一对照基线。

- **段蕴芳（`24300720230`）—— 实验汇总、质检与报告/PPT 整合**
  1. **指标口径统一与数据审计**：制定并校验三项任务的统一统计口径（如推 T 连续 10 步 `hold90/95` 与 `final_hold90/95` 定义、Lift 失败回合不计入成功平均步数分母等），汇编核心汇总记录表并逐一核对权重 SHA-256 校验值与实验出处索引。
  2. **图表视频整理与文档整合**：统筹整理全套高清结果图、关键失败/成功案例对比图及演示视频索引说明，完成小组终版实验报告、7 分钟答辩讲稿与 13 页答辩 PPT 的排版与交叉检查。

---

## AI 使用说明

- **辅助范围**：
  - **代码与环境调试**：在环境安装脚本、数据预处理与评测脚本调试以及结果可视化作图过程中，使用 AI 工具辅助定位报错与整理脚手架代码；
  - **实验整理与文档排版**：使用 AI 工具辅助汇总多组闭环实验评测记录、核对跨任务指标口径与文件索引，以及辅助检查 LaTeX 报告排版与答辩材料结构。
- **人工核验与独立负责**：
  - 所有实验方案设计、关键算法修改、模型训练与闭环仿真运行均由小组成员实际执行；
  - 仓库与报告中的全部实验数据、权重哈希与结论均严格来源于项目实测日志与评测产物，并经小组成员逐项理解、核对与确认。
