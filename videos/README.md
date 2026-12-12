# 演示视频说明

本目录包含 PJ7 各任务的闭环演示视频。

## 推 T Route A v3（82k，纯视觉）

| 文件 | 场景 ID | 结果 | 说明 |
| :--- | :--- | :--- | :--- |
| `routeA_v3_success_753001.mp4` | 753001 | 成功 | 终态覆盖率 0.981 |
| `routeA_v3_success_753006.mp4` | 753006 | 成功 | 终态覆盖率 0.969 |
| `routeA_v3_success_753018.mp4` | 753018 | 成功 | 终态覆盖率 0.975 |
| `routeA_v3_fail_753000.mp4` | 753000 | 失败 | 峰值 0.980、终态 0.680（峰值达标后回落案例） |

## Lift 评测（20/50 demos，seed 33）

| 文件 | 内容 | 说明 |
| :--- | :--- | :--- |
| `lift_success_demo_7.mp4` | 成功案例 | 抓取并抬升到达 4 cm 阈值 |
| `lift_fail_never_crossed_demo_7.mp4` | 失败案例 | 未在 400 步内跨过 4 cm |
| `lift_timeout_K10_demo_36.mp4` | 执行长度 K=10 超时 | 过长开环导致超时 |
| `lift_transient_demo_186.mp4` | transient_lift_no_hold | 抬起后未保持住 |

## 进阶抓取

| 文件 | 内容 | 初态 | 结果 |
| :--- | :--- | :--- | :--- |
| `advanced_dual_arm.mp4` | 双臂交替抓取 A→B→A（三长方体，按偏航对齐腕部） | 774000 / 771000 | 30/30 局、90/90 件 |

## 指标口径

- 推 T：`hold90` 为回合内连续 ≥10 步覆盖率 ≥90%；`final_hold90` 为第 300 步结束时仍 ≥90%；`hold95` / `final_hold95` 阈值 95%。
- 进阶抓取：物体需在双指接触下抬升 ≥80 mm 并保持 10 步，最终放置误差在阈值内。
- 所有评测固定测试初态与随机种子，测试集不参与调参。

## 复现

视频由 `code/task5_pusht/routeA/scripts/eval_panda.py` 与 `code/task4_eval/advanced/` 生成，命令见 `code/README.md`。


## 视频压缩包下载（GitHub Release）

以上 9 段 `.mp4` 闭环演示录像已打包为 `PJ7_demo_videos.zip` 上传至本仓库 Release：

- **Release 下载地址**：[https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final](https://github.com/hrw4549-hub/machine-learning-pj/releases/tag/v1.0-final)
