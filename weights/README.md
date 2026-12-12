# 模型权重说明

本目录存放**主要结果对应的权重**。扩展抓取（双臂三物体随机朝向）使用脚本化 OSC，不训练学习策略，因此没有权重。

## 文件清单

| 文件 | 任务 | 对应结果 | 大小 | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `routeA_v3_82k_seed33_best.pt` | 推 T（Panda 3D） | 100 场景 hold90 93%、final_hold90 85%、hold95 79%、final_hold95 74%（报告表 7 与 4.3 节） | 254 MB | `6e82f8c96862f6596002e20b66612a4767acffe3a1f2aaaf4835a18193ca0b55` |
| `lift20_seed33_step10000.pt` | Lift（20 demos） | 20 demos 成功率 0.950、步数 65.60（报告表 3）；seed 33 执行长度消融（表 4） | 48 MB | `0f7f1334f23983c79ade6021a8661e65fc84af7ce5ede2bdde7510de90cb93e1` |
| `lift50_seed11_step10000.pt` | Lift（50 demos） | 50 demos 成功率 0.950、步数 63.79（报告表 3） | 48 MB | `b0235ae116c7ae9663cce88941881841b29fb876237971c6da1ad3db4a74eef6` |

## 说明

- **推 T**：`routeA_v3_82k_seed33_best.pt` 是 Route A v3（82k）的最终权重，100% 纯视觉，推理时 `exec_steps = 4`、`temporal_ensemble = False`；配置与归一化参数见 `code/task5_pusht/routeA/checkpoints/act_dualview_routeA_v3_82k_seed33/`。
- **Lift**：Lift 的 20/50 对比是 5 个训练种子（11/22/33/44/55）的均值；这里各保留一个代表性权重（20 demos 用 seed 33，50 demos 用 seed 11，作为 50 demos 五种子实验的代表性检查点）。加载方式见 `code/task3_act/scripts/evaluate.py`。
- **扩展抓取**：`code/task4_eval/advanced/` 中的 `evaluate_pick.py`、`evaluate_orientation.py` 使用读取仿真位姿的脚本化 OSC，**无需权重**。

## 校验

```powershell
Get-FileHash -Algorithm SHA256 .\routeA_v3_82k_seed33_best.pt
Get-FileHash -Algorithm SHA256 .\lift20_seed33_step10000.pt
Get-FileHash -Algorithm SHA256 .\lift50_seed11_step10000.pt
```

## 权重下载（GitHub Release）

三个代表性权重合计约 350 MB（不直接存入 Git 历史），请前往本仓库 Release 页面下载：

- **Release 下载地址**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final)

下载后将 3 个 `.pt` 文件放入本地 `weights/` 目录，并按上表核对 SHA-256 校验值。
