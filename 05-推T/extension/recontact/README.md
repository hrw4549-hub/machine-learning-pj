# Panda 推 T 主动重新接触

在几何纠偏、达标保护和停滞续行的基础上，试验低覆盖且持续无接触时主动绕行到 T 块有效推侧，短推一次再交回 ACT。[实验协议](PROTOCOL.md)

沿用[推 T 环境说明](../README.md)。以下命令在本目录执行。`$py`、`$upstream`、`$out` 分别指向 Python、解包后的 Improved Delivery 和实验目录。绘图额外需要 Matplotlib 3.5 或更高。

```powershell
New-Item -ItemType Directory -Force $out | Out-Null
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out -Split development
& $py summarize_recontact.py --root $out --split development
& $py plot_recontact.py --root $out --split development --output $out
```

当 `selection.json` 的 `selected` 为 `recontact` 时，改用 `confirmation` 复跑以上三条评测、汇总和绘图命令。同一目录续跑使用相同分片数和文件哈希，已完整写入的回合自动跳过。可给汇总加上 `--old-stall` 及上一轮含 `confirmation` 的轨迹根目录，复核旧轨迹触发情况。

[实验报告](results/2026-11-30/推T主动重新接触实验报告.md)
