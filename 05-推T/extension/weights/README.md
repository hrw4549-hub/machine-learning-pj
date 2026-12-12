# Panda Push-T ACT++ 权重微调

本实验比较公开示范与原人工接管数据上的两种微调采样方式。在 Panda 闭环开发集选权重，使用独立的初态作确认。见 [实验协议](PROTOCOL.md)。

## 复跑

准备 Python 3.9.21、CUDA 版 PyTorch 2.6、Torchvision 0.21 和上一级目录所列的 Panda 评测依赖。训练读 Zarr v2。用 PowerShell 设置以下路径变量，建议仿真源路径使用英文路径。

- `$py` 指向 Python 解释器。
- `$upstream` 指向解包的 `PJ7_Task5_Improved_Delivery`。同一父目录需有解包的 `PJ7_Task5`，包括 `data` 和 `code/source`。
- `$data` 指向 `PJ7_Task5/data`。
- `$snapshot` 指向 `PJ7_Task5/evidence/data/accepted_human_snapshot.json`。
- `$out` 使用新实验输出目录。训练会创建该目录。

在本目录执行以下命令。

```powershell
& $py -m pip install --target "$out/deps" --no-deps zarr==2.18.2 numcodecs==0.12.1 asciitree==0.3.3 fasteners==0.19 deprecated==1.2.18 wrapt==1.17.3
$env:PYTHONPATH = (Resolve-Path "$out/deps").Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py train_weights.py --upstream $upstream --data-root $data --human-snapshot $snapshot --root $out
& $py audit_training.py --upstream $upstream --data-root $data --root $out
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out -Shards 6
& $py summarize_weights.py --root $out --split development
```

查看 `selection.json`。如其中 `selected` 指向候选，运行确认轮并画图。

```powershell
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out -Split confirmation -Shards 6
& $py summarize_weights.py --root $out --split confirmation
& $py plot_weights.py --root $out --output "$out/figures"
```

只有开发结果时也可以直接运行画图命令。复跑同一评测时保留对应分片数，脚本会核对清单并跳过已写入的回合。若改变评测代码或配置，使用新输出目录。训练日志、权重及其 SHA-256 位于输出目录，结果可由每回合的 300 步轨迹独立重算。批内训练损失的采样分布不同，选模以 Panda 闭环指标为准。

[本机实验报告](results/2026-11-30/推T权重微调实验报告.md)
