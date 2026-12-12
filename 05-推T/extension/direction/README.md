# Panda 推 T 末段纠偏

本目录沿用上一轮评测脚本的模型加载和配置，对决策点做原方向、±10° 的同状态分支比较。[预先约定的实验规则](PROTOCOL.md)包括采样、评分和进入训练的门槛。

在本目录用 PowerShell 运行。填入已搭建的 PyTorch + MuJoCo 环境的 Python 路径、第二份交付目录和一个新输出目录。两个原始交付的目录布局见 [上一轮说明](../README.md)。

```powershell
& $py experiment.py --upstream $upstream --output "$out/probe/shard0" --split probe
& $py fit_selector.py probe "$out/probe" --summary "$out/probe_summary.json"
& $py diagnose_probe.py --upstream $upstream --probe "$out/probe" --output "$out/geometry_diagnostic.json"
& $py plot_probe.py --probe "$out/probe" --summary "$out/probe_summary.json" --output "$out/results"
```

并行可分别指定 `--shard 0 --shards 8` 至 `--shard 7 --shards 8`，并将每个分片输出至对应的 `shardN`。相同配置可续跑。汇总需要同一实验的全部初态。JSON.GZ 中保存轨迹、分支前状态摘要、原始两帧观测和三个分支的结果。图片需 Matplotlib。

[本轮实验结果](results/末段方向纠偏报告.md)包括 59 个决策点的同状态对照、效果图和接触诊断。±10° 仅有 4 个点通过门槛，训练和确认阶段保持未启动。
