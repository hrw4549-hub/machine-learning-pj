# Panda 纠偏的长窗口标签

将旧接触分支重放并接回 ACT，对比 32 步与 64 步成功标签。按场景验证两组等预算 CUDA 权重，并使用新初态做整回合对照。[协议](PROTOCOL.md)

准备前几轮使用的 Panda CUDA 环境。以下 PowerShell 变量依次为 Python、Improved Delivery、原方向分支目录、接触分支目录、上轮审计的 labels.json 路径、本地输出目录。以本目录运行。

```powershell
& ./Run-Probes.ps1 -Python $py -Upstream $upstream -Prior $prior -Probe $probe -Output "$out/probe" -Shards (0..5)
& ./Run-Probes.ps1 -Python $py -Upstream $upstream -Prior $prior -Probe $probe -Output "$out/probe" -Shards (6..7)
& $py train_windows.py --probe "$out/probe" --old-labels $labels --root $out
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out
& $py summarize_windows.py --root $out --split development
& $py plot_windows.py --root $out --output $out
& $py plot_label_cases.py --root $out --short-probe $probe --output $out
```

只有 `selection.json` 选择 `long` 才运行确认集。评测、汇总、绘图命令可分别加 `-Split confirmation`、`--split confirmation`、`--split confirmation`。模型是接触路径选择器，使用同一份 50k ACT++ 执行策略。输出中包含场景留一记录、标签变化、权重哈希和逐回合轨迹。


[本机实验报告](results/2026-11-30/推T长窗口标签实验报告.md)
