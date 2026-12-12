# Panda 推 T 已达标保护

在接触纠偏之前核对最近 10 步的覆盖率。满足全程 ≥95% 时让 ACT 继续运行。若之后覆盖率回落，原接触纠偏仍能在重新满足条件时触发。[实验协议](PROTOCOL.md)

复用接触纠偏环境，`$py`、`$upstream`、`$out` 为 Python、Improved Delivery 和新实验输出目录，`$oldContact` 指向接触纠偏实验含 `development` 和 `confirmation` 的目录。以本目录运行以下 PowerShell 命令。

```powershell
New-Item -ItemType Directory -Force $out
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out
& $py summarize_guard.py --root $out --split development --old-contact $oldContact
& $py plot_guard.py --root $out --output $out --split development
```

`selection.json` 冻结保护规则后可用 `-Split confirmation` 做确认，汇总和绘图也选 `confirmation`。复跑同一结果使用一致的分片数和环境，完整回合自动跳过。


[本机实验报告](results/2026-11-30/推T已达标保护实验报告.md)
