# 推 T 基础数据集与 ACT++ v2 缓存说明（`05-推T/data/`）

本目录用于存放推 T 任务的 2D 公开示范数据、人类在线纠偏轨迹，以及 ACT++ v2 / Sim-to-Sim 阶段的压缩训练缓存。完整数据托管于本仓库 Release **`v1.0-datasets`**：

- **Release 页面**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-datasets)
- **Route A 双视角大规模数据集**：见 [`../routeA/data/README.md`](../routeA/data/README.md)

## 数据包清单

| 压缩包 | 下载大小 | 解压后 | 还原目录 | SHA-256 | 直接下载 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `pusht.zip` | 29.55 MB | ~29.57 MB | `05-推T/data/pusht.zip` 及 `raw/pusht/pusht_cchi_v7_replay.zarr/` | `63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9` | [下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/pusht.zip) |
| `pusht_human_corrections.zip` | 0.94 MB | 1.74 MB | `05-推T/data/human_corrections/`（20 个 `.npz`） | `e65f239796c3895ec092f6541180c93a6d3c41af9f59455b8a27e39ad1027e93` | [下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/pusht_human_corrections.zip) |
| `pusht_act_plus_caches.zip` | 5.35 MB | 10.43 MB | `05-推T/data/caches/`（静止保持与 `FineTail` `.npz` 缓存） | `765168e7ed65695357034312ece0b91645e287d37ffb3daa64bf9e2ca2bad116` | [下载](https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets/pusht_act_plus_caches.zip) |

## 一键自动下载并解压到本目录

在仓库根目录运行：

```bash
python scripts/download_datasets.py --group pusht
```

脚本会自动下载、校验 SHA-256 并解压还原至上述目录结构。
