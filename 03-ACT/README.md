# PJ7 任务 3：Lift ACT 训练与交接

本工程承接小组交付的 Lift 环境与示范，完成用户负责的 ACT 训练流程：数据接口检查、20/50 条示范训练、验证选模、checkpoint、训练曲线和闭环推理交接。实际数值和完成状态以 任务3实验报告（`docs/任务3实验报告.md`） 及 `runs/` 中原始记录为准；离线动作误差不是闭环成功率。

第二轮优化按 [优化计划](OPTIMIZATION_PLAN.md) 执行，当前实际状态见 `optimization/status.json`，冻结配置见 `optimization/campaign.json`。第二轮使用新的封存测试集、5 个训练随机种子及 20/50/100 条示范对照；旧 test20 已在第一轮使用，不能再用于优化选模。第一轮交接包和下文第一轮运行记录保留。第二轮的部署权重由闭环验证选择，不能直接以训练目录中的 `best.pt` 替代。完整步骤见 V2 优化复现与交接（`docs/优化复现与交接.md`）。

第二轮已完成15个独立复验模型和1900个正式测试回合，并通过独立轨迹审计。新60初态上，20/50/100条示范的五种子平均成功率分别为95.00%、95.67%、99.67%；50条模型在随机200初态上为96.40%。标准差、逐种子结果和配对分析见 第二轮正式报告（`optimization/report/second_round_report_zh.md`），汇报内容见 任务3 Pre稿（`docs/任务3_V2_Pre准备.md`）。

视频有两种用途：60回合闭环复跑索引（`optimization/demos/演示索引.md`） 保留全部成功与超时，60回合结果和步数一致、58个成功轨迹一致；两个超时回合后段动作不同，**严格动作轨迹复现失败**，原凭证与差异审计均保留。另有 高清全景动作回放（`optimization/presentation_playback/README_zh.md`），按正式顺序展示首个成功和首个超时，455步高度与正式记录完全相同；它读取已保存动作，不是重新运行策略，也不增加测试分母。

`scripts/complete_optimization.py` 是一次性本地收尾流水线，不重启训练、不创建定时任务、不发送通知；任一步失败立即停止并保留日志。本次首次收尾在严格视频复现门禁停止，随后使用显式 `--review-existing-replay` 仅复核现有录像的有限一致性范围，没有放宽容差或反复重跑。当前归档验收入口为 `delivery/optimization_completion/latest.json`；只有其详细记录 `status=complete` 且含归档SHA256，才能宣称整套交付已完成。交付ZIP另附 `.receipt.json` 和 `.sha256`。

## 交付内容与证据

| 路径 | 用途 |
|---|---|
| `configs/lift_act.json` | 固定 ACT-small 配置和随机种子 |
| `src/data.py` | HDF5 读取、训练子集归一化、轨迹内动作块和 padding mask |
| `src/model.py` | 固定版本官方 ACT 的 9 维状态/7 维动作适配 |
| `src/train.py` | 训练、z=0 验证、best/last 权重、完整恢复状态 |
| `src/policy.py` | checkpoint 推理、执行队列、可选时间集成、reset |
| `scripts/evaluate.py` | 从固定示范初态恢复的闭环评测及视频 |
| `scripts/plot_training.py` | 从真实 CSV 绘制 PNG/PDF 曲线 |
| `vendor/act` | 官方原始源码及 MIT 许可，提交 `742c753c0d4a5d87076c8f69e5628c79a8cc5488` |
| `docs/attachment_audit.md` | 附件内容、哈希、划分和控制接口核验 |
| `docs/source_notes.md` | 官方来源、课件要求、适配差异 |
| `docs/AI与贡献说明.md` | AI 辅助记录及需由本人核对的贡献归属 |

第一轮完整交接包包含源码、配置、数据、实验记录及 best/last 权重。第二轮优化包保留闭环验证选中的正式权重和筛选权重，不包含用于续训的 last.pt；可按记录配置重新训练。两个完整包均无需重新 clone ACT 或解压数据，虚拟环境和下载缓存不随包复制。若只收到源码，可使用下文 `prepare_inputs.py` 从原附件准备；请一并保留两个原始附件和补充的 `DATA_README.md`，保留完整来源链。

## 环境：先明确已验证范围

本次运行平台为 Windows、64 位 Python 3.9.21、RTX 4060 Laptop 8 GB；PyTorch 2.6.0+cu126、torchvision 0.21.0+cu126、NumPy 1.26.4、h5py 3.12.1、matplotlib 3.5.1、IPython 8.18.1。模拟器为 MuJoCo 3.2.7、robosuite 1.5.1，完整关键依赖见两个 requirements 文件；每次实验另有 `pip_freeze.txt`。

第一轮 `.venv` 为节省磁盘而继承已有 DL 环境的系统包。第二轮已用下面的 `setup.ps1` 完成独立、不继承系统包的 `.venv-repro` 安装：14 项测试通过，重跑 200 次训练更新的全部模型张量与原环境完全相同，并通过 2 回合闭环接口检查。证据见 `optimization/clean_environment_verification.json`；这验证了本机干净安装，尚未执行跨机器复现。第二轮调度统一使用 `.venv-repro`。

在项目根目录打开 PowerShell，选择现有的 **64 位 Python 3.9** 完整路径（测得版本为 3.9.21）：

```powershell
.\scripts\setup.ps1 -Python 'C:\path\to\python.exe' -Venv '.venv-repro' -WithEval
$pjPython = Join-Path $PWD '.venv-repro\Scripts\python.exe'
```

只训练可省略 `-WithEval`。脚本从 [PyTorch 官方 cu126 索引](https://pytorch.org/get-started/previous-versions/) 安装匹配的 CUDA wheel，再安装固定依赖。首次安装需联网；不用单独编译 CUDA Toolkit。不同 Python 主/次版本不属于本配方的已测范围；不要直接装最新版 LeRobot 代替该环境。

脚本不会覆盖未知的现有虚拟环境；已有目录缺少本脚本标记、继承系统包或已装固定包版本不一致时停止，使用另一个新的 `-Venv` 目录即可。它检查依赖一致性、CUDA 及默认 bfloat16 AMP 支持。若显卡不支持 bfloat16，需复制配置并将 `amp` 改为 `false`，将该变更作为独立实验记录；默认命令以已测 NVIDIA GPU 为目标。

Windows 上的 robosuite 1.5.1 另需 DLL/GL 兼容处理。`-WithEval` 自动运行 `scripts/fix_windows_robosuite.py`：仅在当前虚拟环境内复制 MuJoCo DLL，并为 Windows 使用 WGL；修改前保留原 `binding_utils.py`，输出修改后文件与 DLL 哈希。本机已应用此修复；它不修改 `vendor/act`，也不会修改环境外的包。参考 [robosuite 安装说明](https://github.com/ARISE-Initiative/robosuite/blob/master/docs/installation.md)。

## 数据准备与固定划分

将下面三处路径替换为收到的文件路径；`--environment-zip` 和 `--data-readme` 可选。解压器检查条目路径、拒绝符号链接和冲突覆盖，并核验图像 HDF5 的固定 SHA256，不执行附件中的安装脚本。

```powershell
& $pjPython scripts/prepare_inputs.py `
  --data-zip 'D:\path\PJ7-Lift-Data.zip' `
  --data-readme 'D:\path\DATA_README.md' `
  --environment-zip 'D:\path\PJ7-安装与交接(1).zip'
```

预期结构：

```text
inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5
inputs/lift_data/data/raw/low_dim_v15.hdf5
inputs/lift_data/splits/train_20.txt
inputs/lift_data/splits/train_50.txt
inputs/lift_data/splits/valid.txt
inputs/lift_data/splits/test.txt
```

原始来源为 [robomimic 官方 Hugging Face 数据集](https://huggingface.co/datasets/robomimic/robomimic_datasets)，版本路径 `v1.5/lift/ph/low_dim_v15.hdf5`；数据由组员下载、划分并渲染为视觉示范后交接，本任务未重新下载。原始文件 200 条示范，提供的视觉文件为所需 90 条、4,337 步；两相机 `agentview`、`robot0_eye_in_hand`，每张为 RGB uint8、128×128。

| 划分 | 示范数 | 转移步数 | 用途 |
|---|---:|---:|---|
| train_20 | 20 | 961 | 小示范数训练 |
| train_50 | 50 | 2,384 | 数量对照；包含 train_20 |
| valid | 20 | 1,026 | 固定验证及 checkpoint 选择 |
| test | 20 | 927 | 留出测试，不能调参或选模 |

train_50、valid、test 两两不交叉。`train_pool.txt` 中部分示范不在视觉 HDF5 内，不用于本工程训练。训练集各自拟合 state/action mean/std，标准差下限 0.01；验证和测试复用对应训练统计量。图像文件 SHA256 为 `0924de350abc138d9b49be221512aa3f8eba8278acb46eee3311cc8d22549270`。

## 训练与恢复

先运行代码检查，再在新的输出目录训练。下列正式命令使用 2,000 更新步、batch 16、seed 42，每 200 步验证；首次训练会下载 torchvision ImageNet ResNet18 权重，加载交付 checkpoint 不会再次下载。

```powershell
& $pjPython -m unittest discover -s tests -v
& $pjPython -m src.train --split train_20 --output runs/lift20_seed42
& $pjPython -m src.train --split train_50 --output runs/lift50_seed42
& $pjPython scripts/plot_training.py runs/lift20_seed42 runs/lift50_seed42
```

交付包若已含同名 `runs/` 结果，复现时改用新的目录，例如 `runs/repro_lift20_seed42` 和 `runs/repro_lift50_seed42`。训练器拒绝覆盖非空目录。只验证流程可加 `--steps 2 --eval-every 1` 并使用独立 `runs/smoke_new`；这不等于训练完成或成功抓取。

从自己的末次保存点续训到总计 4,000 步：

```powershell
& $pjPython -m src.train --split train_20 --output runs/lift20_seed42 `
  --resume runs/lift20_seed42/last.pt --steps 4000
```

恢复检查数据 SHA256、轨迹列表和主要配置；恢复优化器、AMP scaler、抽样生成器和随机数状态。只加载可信的本项目 checkpoint。第一轮使用 `best.pt` 部署；第二轮使用闭环验证选中的 `step_*.pt`。`last.pt` 保存完整续训状态；不要用部署权重替代恢复文件。

每次运行保存：`config.json`、`stats.json`、`runtime.json`、`splits.json`、`env_args.json`、`pip_freeze.txt`、`metrics.csv`、`best.pt`、`last.pt` 和完成后的 `summary.json`。曲线输出为 `runs/figures/training_curves.png` / `.pdf`。若目录没有完成总结，应检查日志和退出状态，不能仅凭存在 checkpoint 认定训练完成。

ACT-small 使用 hidden 128、FFN 512、4 heads、2 层观测 encoder、2 层 CVAE encoder、2 层 decoder、latent 32、K=20；共享双相机 ResNet18，9 维关节/夹爪状态，7 维控制器动作。损失为有效动作 L1+10×KL，优化器 AdamW，主体学习率 1e-4、backbone 1e-5、weight_decay 1e-4、梯度裁剪 1；默认 bfloat16 AMP。验证和选模使用部署时 z=0 的动作块 L1。两个示范规模固定相同更新次数，等效数据遍历次数不同，应在报告中说明。

## 闭环交接与演示

`ACTPolicy(checkpoint, device='cuda', execution_horizon=1, temporal_ensemble=False)` 暴露 `reset()` 和 `select_action(obs)`。每回合重置策略，按配置顺序传入 `robot0_joint_pos`（7）及 `robot0_gripper_qpos`（2）；传入两路 `_image`，保持 HWC RGB uint8。附件的图像方向是 `sim.render(...)[::-1]`，策略内不再翻转、不再 resize。

7 维输出是 OSC_POSE 环境控制输入，经逆归一化和 [-1,1] 限幅，不是关节角。环境使用 HDF5 的完整 `env_args`，包括 Panda、20 Hz 和 `lite_physics=false`。正式演示前先用固定验证初态核对相机、重置和推理：

```powershell
& $pjPython scripts/evaluate.py --checkpoint runs/lift50_seed42/best.pt `
  --split-file inputs/lift_data/splits/valid.txt --episodes 2 `
  --output runs/validation_demo_new --video
```

选定全部配置后，对两组权重使用同一测试初态列表、相同执行长度和成功标准；不要根据测试结果修改权重或超参数：

```powershell
& $pjPython scripts/evaluate.py --checkpoint runs/lift20_seed42/best.pt `
  --split-file inputs/lift_data/splits/test.txt --output runs/test20_new --video
& $pjPython scripts/evaluate.py --checkpoint runs/lift50_seed42/best.pt `
  --split-file inputs/lift_data/splits/test.txt --output runs/test50_new --video
```

默认最大 400 步，方块中心严格高于桌面 4 cm 并连续保持 1 秒（20 Hz 下 20 步）记为成功；从开始到持续成功达成的执行步数仅对成功回合统计，失败/超时单列。评测保存完整协议、逐回合数据、轨迹与可选 MP4，详细字段见 评测交接（`docs/evaluation_handoff.md`）。该测试是从留出示范保存的初态恢复，不能声称覆盖任意随机物体位置。

`--execution-horizon` 表示每次预测后执行多少步再观察，须不超过预测块 K；时间集成 `--temporal-ensemble` 要求执行长度为 1，并每步重预测。更改执行长度应作为单独比较并保存完整设置，不能悄悄改变演示标准。PushT 不在此次任务 3 的已交付训练范围中。

## 提交前核对

保留原始训练 CSV、配置、best/last 权重、数据与划分哈希、评测协议及成功/失败案例。将实际结果与局限填入实验报告，并按 AI 与贡献说明（`docs/AI与贡献说明.md`） 逐项核对成员归属。本人需要能够解释 9/7 维接口、padding、train-only normalization、CVAE 的训练/推理差异及离线与闭环指标的区别。

引用 ACT 论文 [Zhao 等，RSS 2023](https://arxiv.org/abs/2304.13705)、[ACT 官方代码](https://github.com/tonyzhaozh/act)、[robomimic 数据](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html) 与 [robosuite](https://robosuite.ai/)；保留 `vendor/act/LICENSE`，说明 ImageNet 预训练与 ACT-small 结构调整。细节与原始证据见 `docs/source_notes.md`。
