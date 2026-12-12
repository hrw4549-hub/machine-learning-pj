# PJ7 Task 5（Route A v3 @ 82k）：双视角规范化视觉 Panda 3D 推 T

> **主权重**：**`ACT++ Dual-View Route A v3 (seed 33 @ 82k)`**（`routeA_v3_82k_seed33_best.pt`，见 [weights/README.md](../../weights/README.md) 与 Release `v1.0-final`，`step = 82000`，`sha256: 6e82f8c96862f6596002e20b66612a4767acffe3a1f2aaaf4835a18193ca0b55`，`exec_steps = 4`，`temporal_ensemble = False`）  
> **核心特点**：**策略决策端仅输入规范化双视角图像与末端坐标**——不读取显式 T 块位姿向量、覆盖率或接触计数规则（规范化画布由仿真几何渲染，见公共报告第 3.3 节），即可稳定实现全向绕行推挤与高精度终态保持。

---

## 1. 全基准实测成绩总览

### 1.1 Panda 3D 100 个独立配对初态（`767000–767099`，`aligned` + `calibrated`，`auto_lift = False`，300 步）

| 方案 | 推理依赖 | `hold90` | `final_hold90` | `hold95` | `final_hold95` | `mean_max` | `mean_final` | 终态 `<5%` | 跟踪误差 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原 50k 单视角基线 | 规范化图像（单视角） | 78/100 | 73/100 | 35/100 | 32/100 | 0.8407 | 0.8066 | 9 | 2.50 mm |
| 几何短推 + 保护 (`guard`) | 仿真真值位姿/覆盖率 | 78/100 | 78/100 | 59/100 | 58/100 | 0.8498 | 0.8321 | 8 | 2.45 mm |
| `guard` + 停滞续行 (`continuation`) | 仿真真值位姿/覆盖率 | 83/100 | 83/100 | 63/100 | 62/100 | 0.8732 | 0.8570 | 7 | 2.40 mm |
| Route A v2 (`58k`) | 规范化图像（双视角） | 90/100 | 84/100 | **80/100** | **75/100** | 0.9152 | 0.8724 | 8 | 1.40 mm |
| **Route A v3 (`82k`)** | **规范化图像（双视角）** | **93/100** | **85/100** | 79/100 | 74/100 | **0.9303** | **0.9023** | **6** | **1.35 mm** |

- 相比原 50k 基线：`hold90` **+15 个百分点**（`p = 0.0059`）、`final_hold90` **+12 个百分点**（`p = 0.0501`）、`hold95` **+44 个百分点**（`p = 2.40 × 10⁻⁹`）、`final_hold95` **+42 个百分点**（`p = 7.46 × 10⁻⁹`）。
- 相比依赖真值规则的 `continuation`：规范化双视角策略取得 `hold90` **+10 个百分点**、`final_hold90` **+2 个百分点**、`hold95` **+16 个百分点**（`p = 0.0226`）、`final_hold95` **+12 个百分点**，平均终态覆盖率首次突破 **`90%`**（`0.9023`）。

### 1.2 Frozen Panda 3D（20 场景 `753000–753019`，`auto_lift = False`）

| 模型 | `hold90` | `final_hold90` | `hold95` | `final_hold95` | `ever>87%` | `mean_max` | `mean_final` | 跟踪误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ACT++ v2 (`50k`) | 17/20 | 16/20 | 11/20 | 9/20 | — | 0.821 | 0.811 | 2.28 mm |
| Route A v2 (`58k`) | **17/20** | **17/20** | **15/20** | **13/20** | 17/20 | 0.8301 | 0.8197 | **1.45 mm** |
| **Route A v3 (`82k`)** | **17/20** | 16/20 | 13/20 | **13/20** | **19/20** | **0.9189** | **0.8926** | 1.57 mm |

### 1.3 Frozen 2D Push-T（50 场景 `910000–910049`）

| 模型 | `hold90` | `final_hold90` | `hold95` | `final_hold95` | `ever>87%` | `mean_max` | `mean_final` | `held_then_lost` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ACT++ v2 (`50k`) | 36/50 | 34/50 | 21/50 | 20/50 | — | — | 0.729 | 2 |
| Route A v2 (`58k`) | 41/50 | 41/50 | **39/50** | **38/50** | 41/50 | 0.8641 | 0.8607 | **0** |
| **Route A v3 (`82k`)** | **43/50** | **43/50** | 37/50 | 37/50 | **45/50** | **0.9132** | **0.9029** | **0** |

### 1.4 开发集（Dev）表现
- **2D Dev（20 场景，`step 82000`）**：`hold90 = 20/20`、`hold95 = 20/20`、`final_hold90 = 20/20`、`final_hold95 = 20/20`、`mean_final = 0.9737`。
- **Panda Dev（10 场景 `750000–750009`，`step 82000`）**：`hold90 = 9/10`、`hold95 = 9/10`、`final_hold90 = 9/10`、`final_hold95 = 8/10`、`mean_max = 0.9041`、`mean_final = 0.8899`。

---

## 2. 模型输入输出接口

- **图像输入**：`(To=2, 96, 96, 6)` `uint8`，由单张 `512×512` 俯视对齐画布构造（前 3 通道为全桌面 `96×96` 全局视野，后 3 通道为目标区 `[146:366, 146:366]` 裁剪缩放的 `96×96` 特写视野）。
- **状态输入**：`(To=2, 2)` `float32`，最近 2 步机械臂末端平面坐标（棋盘坐标系 `[0, 512]`）。
- **策略输出**：未来 `16` 步绝对目标位置块 `(16, 2)`，闭环执行前 `4` 步（`exec_steps = 4`）。

---

## 3. 目录结构

```text
PJ7_Task5_RouteA_82k_Delivery/
├── README.md
├── manifest.json                                  # 全包文件索引与 SHA-256
├── checkpoints/act_dualview_routeA_v3_82k_seed33/ # config.json、normalization.json、selection.json
├── src/                                           # 双视角 ACT++ 网络、数据增强与 CalibratedPandaPushT 封装
├── scripts/                                       # 训练、数据采集、2D/Panda 评测及独立哈希审计脚本
└── evidence/                                      # 2D 50 / Panda 20 / Panda 100 轨迹与全对照统计
    ├── 2d/
    ├── panda_20/
    ├── panda_100/
    ├── model_hashes.json                          # 主权重 SHA-256 指纹
    └── audit_report.json                          # verify_delivery.py 全量一致性校验报告
```

演示视频（归档于 `v1.0-final` Release `PJ7_demo_videos.zip`，索引见 [videos/README.md](../../videos/README.md)）：
- 高精终态保持：`routeA_v3_success_753001.mp4`（`0.981`）、`routeA_v3_success_753006.mp4`（`0.969`）、`routeA_v3_success_753018.mp4`（`0.975`）
- 峰值达标后末段回落分析案例：`routeA_v3_fail_753000.mp4`（峰值 `0.980`，终态 `0.680`）

---

## 4. 验证与复现命令

### 4.1 纯只读一致性审计（跨平台 Python 3.9+ 即跑）
```bash
python scripts/verify_delivery.py
```

### 4.2 重跑闭环评测（在 `code/task5_pusht/routeA` 目录执行）
```bash
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy

# Frozen 2D 50 场景
python scripts/eval_2d.py \
  --policy-type act_plus \
  --checkpoint ../../weights/routeA_v3_82k_seed33_best.pt \
  --exec-steps 4 --seed-split test \
  --output-dir /tmp/rerun_82k_2d --trace-gz /tmp/rerun_82k_2d/traces.jsonl.gz

# Frozen Panda 3D 20 场景
python scripts/eval_panda.py \
  --policy-type act_plus \
  --checkpoint ../../weights/routeA_v3_82k_seed33_best.pt \
  --proj-mode aligned --servo-mode calibrated --exec-steps 4 \
  --output-json /tmp/rerun_82k_panda20.json --trace-gz /tmp/rerun_82k_panda20_traces.jsonl.gz
```

> **关于训练快照路径说明**：`checkpoints/act_dualview_routeA_v3_82k_seed33/config.json` 为原始训练机上的归档快照，记录了原训练环境的缓存路径（如 `/home/asdfj/cache_routeA/...` 与 `/mnt/project/...`）。闭环推理与 `eval_2d.py` / `eval_panda.py` 评测不读取这些训练路径；如需重训，请通过 `scripts/train_act_dualview.py` 的命令行参数传入本地数据与输出目录。
