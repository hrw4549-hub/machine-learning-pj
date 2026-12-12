# 核心代码讲解（答辩参考）

本文档梳理交付包中最核心的三个源码模块与闭环调优细节，便于现场答辩说明与参数复现。

---

## 1. 数据层修复：[src/data.py](../src/data.py)

### 1.1 `build_stationary_hold_dataset(..., min_cov=0.960)`
- **解决问题**：公开训练集 `166` 条演示中 `>=90%` 覆盖率帧数为 `0 / 20,856`，模型从未学过“到位后停止”，造成闭环后半程推过头漂移。前期阈值设在 `0.935` 时，大量静止样本集中在 `93.5%–94.8%`，使模型在接近 `93.5%` 时过早停住，抑制了 `hold95`。
- **实现细节**：
  - 当 `min_cov >= 0.955` 时收紧姿态生成范围（`xy_span = 4.0`, `ang_span = 0.055`），经 Pymunk + Shapely 精确校验，筛选覆盖率 `>= 96.0%` 且推杆圆盘与 T 块表面距离 `>= 17.5 px` 的 `2,051` 个无穿透静止姿态（`cov` 分位数 `[0.9600, 0.9639, 0.9685, 0.9750, 0.9955]`）。
  - 构造全 16 步预测目标 `actions = agent_pos`，并在 `FastInRamDataset` 中对 `ep.source == "stationary_hold"` 将 `valid_mask` 全置为 `True`，确保 16 步均产生完整的静止监督梯度。

### 1.2 `FastInRamDataset` 与 `sample_fast_mixed_batch`
- 全量图像以 `uint8` 形式预加载至 GPU 显存（约 1.25 GB），批采样与光度/形态学轮廓增强均在 GPU 上向量化执行，无需多进程 DataLoader。
- 支持 `tail_frames = 25` 与 `pub_tail_prob = 0.20`（过采样公开轨迹末端精推进阶段 `4,150` 帧）及 `high_cov_threshold = 0.90`（过采样人类纠偏 `>=90%` 帧 `603` 帧），专门增强 `85% -> 96%+` 的最后几毫米推动精度。

---

## 2. 策略架构与推理：[src/models/act_plus.py](../src/models/act_plus.py)

### 2.1 `ACTPlus`（`v1 -> v2` 核心差异）
- **高分辨率视觉骨干**：修改 `ResNet-18` `layer4` 步幅为 `(1, 1)`，在 `96x96` 图像输入上保留 `6x6 = 36` 个空间特征 Token，附带二维正弦位置编码。
- **保留 ImageNet 原生 `BatchNorm2d` + 绝对坐标动作**：`v1` 采用 GroupNorm + 相对残差动作，在闭环自回归推进时会出现残差累积偏置与预训练特征尺度失配；`v2` 恢复原生 `BatchNorm2d` 与绝对像素目标，并在每次评估与存盘前调用 `recalibrate_bn()` 用 40 批混合分布数据刷新 EMA 模型的 BN 统计均值与方差。

### 2.2 `ACTPlusPolicy.predict()`（`exec_steps = 4`）
- 与部分开源实现常用的指数加权时序集成（`temporal_ensemble`）不同，实验在 2D Dev 上对比证实多模态推T轨迹下均值融合容易引起目标侧犹豫，`exec_steps = 4` 短分段开环在 `hold90` 与 `final_hold90` 上显著优于 `TE`。

---

## 3. Panda 3D Sim-to-Sim 物理仿真：[src/panda_env.py](../src/panda_env.py)

- **`proj_mode = "aligned"`**：修正顶视相机到 2D 规范画布的映射色彩（对齐 `gym-pusht` 的灰/蓝 RGB 调色板），去掉原有渲染中人为添加的黑色粗轮廓，并以 `cv2.INTER_AREA` 抗锯齿下采样，整图像素 MAE 由 `1.393` 降至 `1.127`。
- **`servo_mode = "calibrated"`**：将原始 `20 Hz` 低增益 OSC 控制器升级为 **`50 Hz`、`kp = 1000`、`damping_ratio = 0.95`、`lead = 0.40`**，单步指令位移响应率由 `53.5%` 提升至 `104.6%`，平面跟踪滞后误差由 `9.64 mm` 压低至 `0.61 mm`（静态诊断）/ `1.1–1.8 mm`（闭环动态推块）。正因位置执行达到亚毫米级精度，策略学到的 `Hold@96.0%` 微调动作才能真正传递到物理桌面 T 块。
