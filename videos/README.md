# 演示视频说明

本目录包含 PJ7 各任务的闭环演示视频。

## 推 T Route A v3（82k，双视角规范化观测）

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
| `advanced_dual_arm.mp4` | 先导三方块双臂交替搬运 A→B→A（与报告图 8 同源） | 771000 | 10/10 局、30/30 件 |
| `advanced_dual_arm_state_act.mp4` | 阶段二 `State-ACT` 神经策略双臂交替搬运（随机朝向三长方体，偏航对齐抓取） | 855200 | 30/30 局、90/90 件（该局全成功，三件放置误差 5.62 / 9.81 / 7.04 mm） |

注：进阶任务两阶段完整评测脚本（含阶段一偏航对齐消融与阶段二 `State-ACT`）、权重及逐局 JSON 汇总见 `04-Lift评测/advanced/`。

## 指标口径

- 推 T：`hold90` 为回合内连续 ≥10 步覆盖率 ≥90%；`final_hold90` 为回合最后连续 10 步（第 291–300 步）均 ≥90%；`hold95` / `final_hold95` 同理，阈值为 95%。
- 进阶抓取：物体需在双指接触下抬升 ≥80 mm 并保持 10 步，最终放置误差在阈值内。
- 所有评测固定测试初态与随机种子，测试集不参与调参。

## 复现

视频由 `code/task5_pusht/routeA/scripts/eval_panda.py` 与 `code/task4_eval/advanced/` 生成，命令见 `code/README.md`。
