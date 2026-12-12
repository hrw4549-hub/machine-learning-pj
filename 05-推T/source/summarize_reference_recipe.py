"""Write the Chinese final report exclusively from verified completion artifacts."""
from __future__ import annotations

import json
from pathlib import Path


def pair_counts(assessment, a, b, metric):
    def success_map(name):
        rows = (assessment / "final" / name).glob("episode_*.json")
        data = [json.loads(path.read_text()) for path in rows]
        return {episode["seed"]: episode[metric]["success"] for episode in data}
    a_scores, b_scores = success_map(a), success_map(b)
    assert a_scores.keys() == b_scores.keys() and len(a_scores) == 50
    return {
        "both_success": sum(a_scores[s] and b_scores[s] for s in a_scores),
        "new_only_success": sum(a_scores[s] and not b_scores[s] for s in a_scores),
        "baseline_only_success": sum(b_scores[s] and not a_scores[s] for s in a_scores),
        "neither_success": sum(not a_scores[s] and not b_scores[s] for s in a_scores),
    }


def write_results(assessment: Path, reference: Path, results, selected, repeated):
    from correction_data import write_json

    reference_review = json.loads((reference / "fresh_review/summary.json").read_text())
    failure = json.loads((assessment / "failure_analysis.json").read_text())
    audit = json.loads((assessment / "metric_audit.json").read_text())
    assert audit["passed"] and audit["episodes_checked"] == 350
    selected_name = f"new_seed{selected['seed']}"
    new = next(row for row in results if row["name"] == selected_name)
    comparisons = {baseline: {metric: pair_counts(assessment, selected_name, baseline, metric)
                             for metric in ("hold90", "hold95")}
                   for baseline in ("old50", "old166", "released_reference", "local_reference")}
    write_json(assessment / "paired_comparison.json", comparisons)
    n87 = reference_review["review"]["0.87"]["success_count"]
    n95 = reference_review["review"]["0.95"]["success_count"]
    lines = [
        "# 推 T：复现与重训实测结果",
        "",
        "训练、固定初态评测、覆盖率复算均完成。运行方法与训练原理见"
        "[复现与重训指南](../../开源ACT推T_复现与重训指南.md)。",
        "",
        "## 开源仓库：发布权重与本机重训",
        "",
        "下表都是开源仓库原来 50 个评测初态的结果，覆盖率严格超过门槛一次就算成功。",
        "",
        "| 权重 | >87% | >95% |",
        "|---|---:|---:|",
        "| 作者报告 | 32/50 | 21/50 |",
        "| 作者发布权重，本机重跑 | 32/50 | 13/50 |",
        f"| 本机从头重训 40,000 步，开发集选第 {reference_review['best_step']:,} 步 | {n87}/50 | {n95}/50 |",
        "",
        "本机重训从 ImageNet 预训练骨干和新初始化的 ACT 层开始，独立完成 40,000 次更新。"
        "这里数的是瞬时达标；后面自己的实验同时检查连续 10 步。",
        "",
        "## 同初态、同口径对照",
        "",
        f"选中新版种子 **{selected['seed']}**，检查点 **{selected['best_step']:,} 步**。"
        f"根据开发集主指标 {selected['development']['hold90_successes']}/20 锁定模型后，"
        "才运行最终 50 个场景。各模型都运行 300 步。"
        "按用户允许的范围，训练前将主覆盖门槛设为 90%，同时保留 95% 严格指标。",
        "",
        "| 方法 | ≥90%×10 步 | ≥95%×10 步 | 曾 >87% | 结束仍≥90%×10 步 | 平均最高覆盖 | 最后一帧平均覆盖 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        marker = "（选中）" if row["name"] == selected_name else ""
        lines.append(f"| {row['label']}{marker} | {row['hold90_successes']}/50 | "
                     f"{row['hold95_successes']}/50 | {row['ever_gt87_successes']}/50 | "
                     f"{row['final_hold90_successes']}/50 | {row['mean_max_coverage']:.1%} | "
                     f"{row['mean_final_coverage']:.1%} |")
    lines += ["", "### 新模型比原模型多成功了哪些场景", ""]
    for baseline in ("old50", "old166"):
        row = next(row for row in results if row["name"] == baseline)
        counts = comparisons[baseline]["hold90"]
        delta = 100 * (new["hold90_successes"] - row["hold90_successes"]) / 50
        lines.append(f"- 对比{row['label']}：90% 持续成功率差 **{delta:+.0f} 个百分点**；"
                     f"{counts['new_only_success']} 个初态仅新版成功，"
                     f"{counts['baseline_only_success']} 个仅旧版成功。")
    lines += ["", "下列波动来自 3 个训练种子，用均值 ± 样本标准差表达。", ""]
    for key, label in (("hold90_successes", "90% 持续"), ("hold95_successes", "95% 持续")):
        row = repeated[key]
        lines.append(f"- {label}：{row['mean_rate']:.1%} ± {100*row['sample_std_rate']:.1f} 个百分点。")
    categories = failure["policies"][selected_name]
    lines += [
        "",
        "## 新版失败与保持分析",
        "",
        f"- 从未达到 90%：{categories['never_reached_90']['count']}/50。",
        f"- 曾达 90% 但没有连续 10 步：{categories['reached_90_not_held']['count']}/50。",
        f"- 一度保持 10 步、到最后不再保持：{categories['held_90_then_lost']['count']}/50。",
        f"- 结束时仍满足连续 10 步：{categories['held_90_at_end']['count']}/50。",
        "",
        "第三类包含推过头、弹开或后来再靠近但没有及时保持等可能性。"
        "覆盖率曲线能确认何时丢失达标，不能单独确认具体是哪次碰撞导致。",
        "",
        "代表性案例（每段完整 300 步）：",
        "",
    ]
    case_labels = {"never_reached_90": "从未达标", "reached_90_not_held": "短暂达标",
                   "held_90_then_lost": "保持后丢失", "held_90_at_end": "最后仍保持"}
    for kind, case in failure["selected_model_examples"].items():
        seed = case["seed"]
        lines.append(f"- [{case_labels[kind]} · 场景 {seed}](selected_examples/scene_{seed}.mp4)："
                     f"最高 {case['max_coverage']:.1%}，最后 {case['final_coverage']:.1%}。")
    lines += [
        "",
        "## 如何解释这组结果",
        "",
        "新方案同时改了网络结构、优化设置、动作执行节奏和数据混合，不能从这个对照单独"
        "估计人工纠偏或单一超参的贡献。大多数场景能否成功，要同时看主指标、严格指标和三种子波动；"
        "不能只挑最好看的视频，也不能用训练损失代替闭环成功率。",
        "",
        "完整原始记录见 [final_results.json](final_results.json)、[metric_audit.json](metric_audit.json) "
        "和 [failure_analysis.json](failure_analysis.json)。",
        "",
        "案例导出初次被过严的浮点完全相等检查拦住。核对发现 300 步动作完全相同，"
        "四个案例中有一个的几何覆盖值相差最大 3.33×10⁻¹⁶，持续成功判断完全一致。"
        "修正为动作精确相等、覆盖值绝对误差 ≤10⁻¹² 后，四个完整视频核验通过。"
        "详见 [video_audit.json](selected_examples/video_audit.json)。",
        "",
    ]
    target = assessment / "推T_复现重训实测报告.md"
    temporary = target.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(target)
