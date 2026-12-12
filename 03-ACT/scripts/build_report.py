# -*- coding: utf-8 -*-
"""Assemble the task-3 report and figures from completed experiment files."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main():
    rows = []
    for n in (20, 50):
        train = read(f"runs/lift{n}_seed42/summary.json")
        offline = read(f"runs/lift{n}_seed42/offline_valid/summary.json")
        rollout = read(f"runs/lift{n}_test/summary.json")
        assert rollout["complete"] and rollout["executed_episodes"] == 20
        rows.append({"demonstrations": n, "train_transitions": train["train_transitions"],
                     "iterations": train["steps"], "seed": 42, "best_step": train["best_step"],
                     "val_chunk_raw_l1": offline["raw_masked_chunk_l1"],
                     "val_first_action_raw_l1": offline["raw_first_action_l1"],
                     "successes": rollout["successes"], "episodes": 20,
                     "success_rate": rollout["success_rate"],
                     "completion_steps_success_mean": rollout["completion_steps_mean_success_only"],
                     "completion_steps_success_median": rollout["completion_steps_median_success_only"],
                     "timeouts": rollout["timeouts"], "failures": rollout["failures"],
                     "train_wall_seconds": train["elapsed_seconds"]})
    out = ROOT / "runs/experiment_table.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), constrained_layout=True)
    x, colors = np.arange(2), ["#1f77b4", "#e88018"]
    axes[0].bar(x, [r["success_rate"] * 100 for r in rows], color=colors, width=.55)
    for i, row in enumerate(rows):
        axes[0].text(i, row["success_rate"] * 100 + 3, f'{row["successes"]}/20', ha="center")
    axes[0].set(title="Fixed test initial states", ylabel="Success rate (%)", ylim=(0, 114))
    for i, n in enumerate((20, 50)):
        values = read(f"runs/lift{n}_test/summary.json")["completion_steps_values_success_only"]
        axes[1].scatter(np.full(len(values), i) + np.linspace(-.08, .08, len(values)), values,
                        color=colors[i], alpha=.75, s=24)
        axes[1].plot([i-.2, i+.2], [np.mean(values)]*2, color="black", linewidth=2)
    axes[1].set(title="Successful episodes only", ylabel="Completion steps (incl. 20-step hold)")
    axes[2].bar(x, [r["val_first_action_raw_l1"] for r in rows], color=colors, width=.55)
    axes[2].set(title="Validation action error (z=0)", ylabel="First-action MAE (controller input)", ylim=(0, .12))
    for ax in axes:
        ax.set_xticks(x, ["20 demos", "50 demos"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True); ax.grid(axis="y", alpha=.2)
    fig.savefig(ROOT / "runs/figures/results.png", dpi=180)
    fig.savefig(ROOT / "runs/figures/results.pdf")
    plt.close(fig)
    table = "\n".join(f'| {r["demonstrations"]} | {r["best_step"]} | {r["val_chunk_raw_l1"]:.6f} | {r["val_first_action_raw_l1"]:.6f} | {r["successes"]}/20 ({r["success_rate"]:.0%}) | {r["completion_steps_success_mean"]:.2f} | {r["timeouts"]} |' for r in rows)
    failures = [r for r in read("runs/lift20_test/episodes.json") if r["status"] != "success"]
    failure_table = "\n".join(f'| {r["demo_id"]} | {r["status"]} | {r["max_cube_height_above_table_m"]*100:.3f} | {r["max_consecutive_success_steps"]} |' for r in failures)
    replay = read("runs/expert_replay_demo0/expert_replay.json")
    report = f'''# PJ7 任务 3：Lift ACT 实验报告

本次完成了任务 3 的可复现代码、真实 GPU 训练、20/50 条示范对照、权重与日志，并为任务 4 提供了闭环评测基线和完整视频。数据与环境沿用小组附件；PushT 不在本次训练范围。原课件是要求来源，未将其内容当作额外操作授权。

## 1. 已完成结果

| 训练示范数 | 验证选中迭代 | 验证动作块 L1（原控制尺度） | 验证首动作 L1（原控制尺度） | 固定测试成功率 | 成功平均完成步数 | 超时 |
|---:|---:|---:|---:|---:|---:|---:|
{table}

两组都训练了 2,000 次迭代，batch=16，seed=42；每组只选择验证集动作块误差最小的 checkpoint。测试环境、初态、执行长度、成功定义完全相同。20 条模型 4 个超时，50 条模型无超时；两组均没有运行异常或其他提前终止失败。

**20/20 是这 20 个预先固定初态上的观察结果，不代表任意随机位置、其他形状、真实机器人或多随机种子的总体成功率。** 这里只有一个训练种子，不作显著性判断。成功回合平均步数的分母分别为 16 和 20，不能把两组均值的差全部解释为同一回合集上的加速。

![固定初态评测与验证动作误差](../runs/figures/results.png)

## 2. 数据与接口

原始数据来自 [robomimic 官方 Hugging Face 数据集](https://huggingface.co/datasets/robomimic/robomimic_datasets)，`v1.5/lift/ph/low_dim_v15.hdf5`。组员已完成下载、划分和图像渲染；本任务使用交接数据，没有重复下载。补交的 DATA_README.md 已归档到 `inputs/lift_data/`。原始 200 条/9,666 步；视觉数据 90 条/4,337 步，双相机共 8,674 帧。

train_20=20 条/961 步，train_50=50 条/2,384 步；train_20 是 train_50 的子集。valid=20 条/1,026 步，test=20 条/927 步，train_50/valid/test 两两互斥。valid 保留官方验证划分，test 是从官方 train 中预留的自定义测试集合。图像文件 SHA256 为 `0924de350abc138d9b49be221512aa3f8eba8278acb46eee3311cc8d22549270`。

观测使用 7 维 robot0_joint_pos 与 2 维 robot0_gripper_qpos；相机 agentview、robot0_eye_in_hand，RGB uint8 128×128。HDF5 THWC 转为 NCHW，先除以255，再使用 ImageNet 均值和标准差。数据图像已经来自 flipud(sim.render)，训练不再次翻转；在线评测使用同样方向。

动作是 7 维 OSC_POSE 控制输入：平移3、旋转3、夹爪1；不是关节角目标，也不提前乘控制器输出缩放系数。环境完整使用 env_args：Panda、20Hz、BASIC/OSC_POSE、world delta、lite_physics=false。推理后逆归一化并裁剪到 [-1,1]，由控制器进行实际映射。夹爪方向经独立试验确认：负值开、正值闭。

## 3. ACT 实现与训练设置

复用 [ACT 官方代码](https://github.com/tonyzhaozh/act/tree/742c753c0d4a5d87076c8f69e5628c79a8cc5488)，保留原源码与许可；通过独立适配层替换原 14 维输入/输出假设。共享双相机 ImageNet ResNet18，hidden=128、FFN=512、heads=4、观测 encoder=2 层、CVAE encoder=2 层、decoder=2 层、latent=32、K=20，参数量 12,575,112。这是课程用 ACT-small 配置，不是声称复现原论文完整规模。适配层使用 decoder 最后层，两层均有梯度。

训练损失为有效动作元素的平均 L1 + 10×KL；KL 对32维latent求和、对batch平均。动作块 actions[t:t+20] 与 obs[t] 对齐，不能跨回合；不足部分在归一化后补零，并从损失和posterior attention中掩码。只从当前 train_20/train_50 拟合均值/标准差，下限0.01；valid/test不参与拟合。

AdamW：主体 lr=1e-4，backbone lr=1e-5，weight_decay=1e-4，gradient clip=1。bfloat16 AMP，KL计算float32；两组均无跳过更新。均匀有放回采样 transition，2,000×16=32,000 个起始帧样本；等效遍历分别约33.30和13.42次，因此这是相同迭代预算对照，而不是相同epoch对照。

验证每200步使用全部1,026个验证起始帧，z=0，不输入真值动作编码潜变量；选模依据 masked chunk L1。两组的标准化尺度不同，横向量化比较采用逆归一化后的原控制尺度误差。原尺度仍是无量纲控制输入，不是米或弧度。

实测训练耗时约 {rows[0]['train_wall_seconds']:.1f} 秒与 {rows[1]['train_wall_seconds']:.1f} 秒（含验证与保存）；后者部分时段与其他检查并行，不作吞吐性能比较。训练损失继续下降而验证误差未持续改善，因此交付 best.pt，而不是把最后迭代当最优模型。

![真实训练曲线](../runs/figures/training_curves.png)

曲线来自 metrics.csv；归一化误差适合各自训练进程诊断，跨模型比较以表中的原控制尺度为准。初始随机模型只记录为基线，本次最优权重从训练后的检查点中选择。

## 4. 闭环测试协议与失败分析

测试前协议见 [冻结记录](FROZEN_EVALUATION.md)。使用 `splits/test.txt` 的20个原始 model_file 与 states[0]，按固定顺序恢复；两组机器人关节和夹爪初态与保存观测的最大绝对误差都为0。完整数据/权重/初态/XML哈希、版本与控制器配置见各测试目录 protocol.json。

每次预测20步，但只执行第1步后重新观测，关闭时间集成。成功：方块中心严格高于桌面4cm，连续保持20个控制步（1秒）；最多400步。完成步数包括保持时间，只对成功回合统计。视频包括全部成功与失败回合，逐步动作与高度保存在 trajectory.jsonl。

20条模型的4个失败回合均为超时，整个回合未达到4cm阈值：

| 初态 | 结束状态 | 最大离桌高度/cm | 最长连续成功步数 |
|---|---|---:|---:|
{failure_table}

demo_65 末帧显示夹爪与方块分离，未形成有效抓取；其他回合仅据轨迹归类为“未达到高度阈值”，不推测尚未逐帧确认的碰撞或视觉原因。50条模型在同一初态集合都成功，其中demo_150用了116步，说明成功结果仍有速度差异。可进一步在新保留初态或多个训练seed上检验稳定性，不继续使用已查看的测试集调参。

演示素材：成功案例 [50条模型 demo_9](../runs/lift50_test/000_demo_9.mp4)；失败案例 [20条模型 demo_65](../runs/lift20_test/009_demo_65.mp4)。视频256×128由两路原始128×128画面拼接，展示真实模型预测，无专家动作替代。

## 5. 复现、验证和边界

Windows、Python3.9.21、RTX4060 Laptop 8GB；torch2.6.0+cu126、torchvision0.21.0+cu126、MuJoCo3.2.7、robosuite1.5.1。Windows兼容修复在脚本中明确记录：DLL路径与WGL；NumPy/SciPy采用venv内PyPI wheel以消除继承conda环境的OpenMP重复运行库，未使用KMP_DUPLICATE_LIB_OK。

10项自动测试通过，覆盖数据隔离、尾部padding、图像方向、9/7维适配、反向传播、全部decoder层梯度、checkpoint加载、零动作时序集成、reset和masked loss梯度。实际GPU恢复验证：连续4步与2步保存再恢复至4步的全部模型张量完全相等、最大差0，sampler/CPU/CUDA随机状态一致。证据：`runs/resume_verification.json`。

另对valid demo_0连续回放59步原专家动作；最大方块高度 {replay['max_cube_height_above_table_m']:.6f} m，最大保存state差 {replay['max_state_abs_error']:.6f}、最大proprio差（含动作执行后对next_obs比较） {replay['max_proprio_abs_error']:.6f}；动作前对obs比较的最大误差为0.002277。这说明存在连续回放漂移，不能宣称完整轨迹逐位复现；state含不同量纲字段，最大值只作诊断。该回放是独立环境检查，不计入任何模型成功率。

本机实测使用复用既有PyTorch的venv；独立干净安装脚本已检查语法、依赖pin和防覆盖逻辑，但**尚未在另一台机器或全新环境完整复现**。具体操作从 [README](../README.md) 开始。提交前由小组在目标机器执行一次安装、加载权重演示，并核对成员贡献；本次没有替用户编造个人贡献或未运行的PushT结果。

## 6. 交接给任务4/6

- 使用 `runs/lift50_seed42/best.pt` 做本轮主演示；`last.pt`用于续训。更换模型或执行长度需另记实验。
- 报告表格可用 `runs/experiment_table.csv`；图表见 `runs/figures/*.png` 与 `.pdf`；完整回合记录/视频见 `runs/lift20_test`、`runs/lift50_test`。
- 本轮测试已查看。后续拓展应另建评测集，并保留当前冻结基线；不得将此次100%泛化到未测分布。
- Pre可按 [任务3汇报提纲](任务3_Pre素材.md) 组织；个人需能解释9/7接口、CVAE、padding、验证选模及成功阈值。

## 参考与AI使用

[Zhao等，Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware，RSS2023](https://arxiv.org/abs/2304.13705)；[ACT固定源码](https://github.com/tonyzhaozh/act/tree/742c753c0d4a5d87076c8f69e5628c79a8cc5488)；[robomimic数据说明](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)；[robosuite](https://robosuite.ai/)。ImageNet预训练来自torchvision的ResNet18 IMAGENET1K_V1。详细引用和适配差异见 [来源说明](source_notes.md)，AI辅助及贡献核对见 [AI与贡献说明](AI与贡献说明.md)。
'''
    (ROOT / "docs/任务3实验报告.md").write_text(report, encoding="utf-8")
    pre = f'''# 任务3 Pre素材（可整合进小组PPT）

## 第1页：我的任务与接口
ACT把双相机图像+9维本体观测映射为20步×7维动作块。数据/环境由任务1、2交接，我负责训练适配、验证与权重交付。动作是OSC_POSE输入，不是关节角。

## 第2页：实验怎么保证可比较
20/50条嵌套示范；同seed42、同2,000迭代、batch16、相同网络和学习率；各自仅用训练集归一化；验证选best；测试前冻结20个初态、4cm/1秒、400步、每步重预测。

## 第3页：训练曲线与模型选择
插入 ../runs/figures/training_curves.png。训练loss下降不等于闭环成功；best分别在200/600迭代。展示原控制尺度验证首动作L1：0.095058 → 0.081970。

## 第4页：结果和演示
插入 ../runs/figures/results.png。20条：16/20、成功均值84.00步；50条：20/20、66.65步。播放 ../runs/lift50_test/000_demo_9.mp4（真实策略，20Hz）。强调100%仅对应固定20初态、单训练seed。

## 第5页：失败与交付
20条的demo_65/77/138/181均未达到4cm而超时；播放 ../runs/lift20_test/009_demo_65.mp4。交付代码、配置、best/last、CSV、40个测试视频、AI与引用说明。恢复训练已验证权重逐位一致；跨机器干净安装仍需小组提交前核验。

## 答辩准备
- 训练时CVAE从真值动作编码z；部署z=0。验证也z=0避免条件泄漏。
- 尾部padding既不能贡献loss，也不能作为posterior有效token。
- mean/std只来自各自train；原尺度动作误差用于跨组比较。
- 成功步数含保持20步，只统计成功；超时400步不混入均值。
- 本次AI参与了代码、调试和文档；实际角色分工应按本人完成情况核对。
'''
    (ROOT / "docs/任务3_Pre素材.md").write_text(pre, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
