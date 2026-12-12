# Lift 数据集文件说明与下载入口（`02-Lift数据/data/`）

本目录为 Lift 任务数据集的本地存放位置。由于单个图像 HDF5 文件超过 GitHub 100 MB 单文件限制，原始与处理后数据托管于本仓库 Release **`v1.0-datasets`**：

- **Release 页面**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets)
- **数据建库与格式说明**：见上一级 [`../DATA_README.md`](../DATA_README.md)

## 数据文件清单

| 文件 | 本地目标路径 | 大小 | SHA-256 | 直接下载 |
| :--- | :--- | :---: | :--- | :--- |
| `low_dim_v15.hdf5` | `02-Lift数据/data/raw/low_dim_v15.hdf5` | 20.11 MB | `2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540` | [下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/low_dim_v15.hdf5) |
| `lift_ph_image128_90demos.hdf5` | `02-Lift数据/data/processed/lift_ph_image128_90demos.hdf5` | 139.56 MB | `0924de350abc138d9b49be221512aa3f8eba8278acb46eee3311cc8d22549270` | [下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/lift_ph_image128_90demos.hdf5) |

## 一键自动下载并校放到本目录

在仓库根目录运行：

```bash
python scripts/download_datasets.py --group lift
```

脚本会自动下载以上两个 `.hdf5` 文件到 `raw/` 与 `processed/` 子目录并完成 SHA-256 校验（已存在且校验通过的文件会自动跳过）。
