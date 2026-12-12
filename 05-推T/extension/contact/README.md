# Panda Push-T 接触纠偏

使用 ACT++ 50k，重放 Panda 上接近目标的局面，验证带绕行路径的短推能否纠正 T 块。所有物理分支、排序拟合和闭环选择规则见 [实验协议](PROTOCOL.md)。

## 复跑

沿用上一级目录的环境，并准备方向试验的 `probe/shard0` 至 `probe/shard7` 归档。推荐使用英文路径保存两份仿真源目录。PowerShell 的 `$py`、`$upstream`、`$archives`、`$out` 分别指向 Python、解包的 Improved Delivery、方向试验的 probe 目录和新输出目录。以仓库当前目录运行以下命令。

```powershell
& ./Run-Probe.ps1 -Python $py -Upstream $upstream -Probe $archives -Output "$out/probe"
& $py summarize_probe.py --source "$out/probe" --output $out
& $py plot_probe.py --source "$out/probe" --output $out
& $py fit_contact_selector.py --source "$out/probe" --output $out --upstream $upstream
& ./Run-ClosedLoop.ps1 -Python $py -Upstream $upstream -Root $out
& $py summarize_closed_loop.py --root $out --split development
& $py plot_closed_loop.py --root $out --split development --output $out
```

仅当 `selection.json` 冻结几何纠偏时运行确认。

```powershell
& ./Run-ClosedLoop.ps1 -Python $py -Upstream $upstream -Root $out -Split confirmation
& $py summarize_closed_loop.py --root $out --split confirmation
& $py plot_closed_loop.py --root $out --split confirmation --output $out
```

原始轨迹为逐回合 `.json.gz`。复跑使用相同分片数并核对各分片清单，完整归档的回合自动跳过。训练的选择器在 `selector.json`，按场景留一的预测见 `selector_cv.json`。

## 导出有效纠偏示范

下面的命令重放每个通过验收的最佳分支并核对轨迹。NPZ 中的两帧图像、两步位置与当前动作按动作执行前对齐，覆盖率和物块位姿则在执行后记录。训练和验证须按场景种子分组。可用 `phase` 字段筛选接近、推进和保持步骤。

```powershell
& $py export_corrections.py --upstream $upstream --prior $archives --source "$out/probe" --summary "$out/probe_summary.json" --output "$out/corrections"
```

[本机实验报告](results/2026-11-30/推T接触纠偏实验报告.md)
