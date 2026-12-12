# Route A 双视角推 T 训练数据集说明（`05-推T/routeA/data/`）

本目录用于存放纯视觉双视角策略 **`Route A v3 (82k)`** 使用的 5 组合成教师示范与 Handoff-DAgger 在线纠偏数据（每条帧序列为 `96×96×6` 双路对齐画布）。

由于原始未压缩 `.npy` 数据累计约 **16.40 GB**，已通过高压缩率 Zip64 打包（压缩后累计约 **1.38 GB**；其中两份较大压缩包拆分为 100 MiB 分卷便于稳定上传下载）发布于本仓库 Release **`v1.0-datasets`**：

- **Release 页面**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets)
- **Route A 完整说明与评测命令**：见 [`../README.md`](../README.md)

## 一键自动下载、校验、合并与解压（推荐）

在仓库根目录运行（全部解压约需预留 17 GB 本地磁盘空间；脚本会自动处理分卷合并与 SHA-256 校验）：

```bash
# 下载并解压全部 5 组 Route A 数据到 05-推T/routeA/data/
python scripts/download_datasets.py --group routeA

# 或仅下载较小的静止保持数据集示例
python scripts/download_datasets.py --only routeA_dualview_hold960.zip
```

## 数据集清单

| 数据集 | 上传形式 / 大小 | 解压后大小 | 目标子目录 | 完整压缩包 SHA-256 | 说明 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `routeA_dualview_hold960.zip` | 单包（8.08 MB） | 105.52 MB | `dualview_hold960/` | `c6836e1a3037cc992a4b5e9e98dd274a546701df7cb9caaf0c71151cdecf975a` | 静止保持双视角数据（[下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_dualview_hold960.zip)） |
| `routeA_dagger_round1_300.zip` | 单包（112.12 MB） | 1,332.87 MB | `dagger_round1_300/` | `e484c86b0899a38ab0336642c869ecf6adaf6396d9b97bb2c1b924720eff703a` | DAgger 第 1 轮 300 条（[下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_dagger_round1_300.zip)） |
| `routeA_dagger_round2_250.zip` | 单包（135.32 MB） | 1,600.91 MB | `dagger_round2_250/` | `d3716d2fe7e08d6b398d31c2858118803b71a187ce7aede26b4838d212dda3c6` | DAgger 第 2 轮 250 条（[下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_dagger_round2_250.zip)） |
| `routeA_teacher_wrap_recovery_400.zip` | 5 分卷（405.39 MB） | 4,750.24 MB | `teacher_wrap_recovery_400/` | `3f0ca63eb91003f27683315ed9b806c074afadda45d46f1819b33a435982ebdb` | 全向绕行恢复 400 条（见下表分卷） |
| `routeA_teacher_demos_800.zip` | 8 分卷（787.60 MB） | 9,408.37 MB | `teacher_demos_800/` | `a55c0944598552d341f47d62500eb2afc4142f8c14a6812f95b1dfef21b6b940` | MPC 教师示范 800 条（见下表分卷） |

<details>
<summary>手动分卷下载与合并命令（若不使用 download_datasets.py，可展开查看）</summary>

- `routeA_teacher_wrap_recovery_400.zip`（`.part01`–`.part05`）：
  - [part01](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_wrap_recovery_400.zip.part01) · [part02](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_wrap_recovery_400.zip.part02) · [part03](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_wrap_recovery_400.zip.part03) · [part04](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_wrap_recovery_400.zip.part04) · [part05](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_wrap_recovery_400.zip.part05)
- `routeA_teacher_demos_800.zip`（`.part01`–`.part08`）：
  - [part01](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part01) · [part02](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part02) · [part03](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part03) · [part04](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part04) · [part05](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part05) · [part06](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part06) · [part07](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part07) · [part08](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/routeA_teacher_demos_800.zip.part08)

Linux/macOS 合并命令：`cat routeA_teacher_wrap_recovery_400.zip.part* > routeA_teacher_wrap_recovery_400.zip`  
Windows CMD 合并命令：`copy /b routeA_teacher_wrap_recovery_400.zip.part01+routeA_teacher_wrap_recovery_400.zip.part02+... routeA_teacher_wrap_recovery_400.zip`

</details>
