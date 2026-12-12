# Panda 推 T 停滞续行与交接包对照

用交接包的 ACT++ 50k 权重，对比交接包策略、几何纠偏加达标保护、以及仅在低覆盖停滞时延长一次动作块的方案。[实验协议](PROTOCOL.md)

Python 环境和两份交接包的同级解包方式见[上级说明](../README.md)。以下命令在本目录运行。填写 `$py`、`$upstream`、`$out` 为 Python、解包的 Improved Delivery 和新输出目录。

```powershell
New-Item -ItemType Directory -Force $out | Out-Null
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out -Split development
& $py summarize_stall.py --root $out --split development
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out -Split confirmation
& $py summarize_stall.py --root $out --split confirmation
& $py plot_stall.py --root $out --output $out
```

开发集汇总生成 `selection.json`。确认集核对冻结的规则、权重、评测代码和运行环境。复跑使用同样的分片数，已完成回合会跳过。每个压缩轨迹包含完整 300 步覆盖率、初态、动作目标与干预记录。绘图额外需要 Matplotlib 3.5 或更高。

[配对确认报告](results/2026-11-30/推T停滞续行与交接包对照报告.md)
