# Push-T 数据质量审计与标签清洗

先审计二维公开及人工示范，再用同预算 CUDA 训练比较两种 Panda 纠偏标签。原始数据只读。实验口径见 [协议](PROTOCOL.md)。

## 复跑

使用现有 Panda 评测代码所需的 MuJoCo、robosuite、CUDA PyTorch 和上游 ACT++ 交付环境。数据审计另需 Zarr v2，依赖见上一级 `weights/README.md`。将 PowerShell 变量 `$py` 指向 Python，`$upstream` 指向 Improved Delivery，`$data` 和 `$snapshot` 指向公开数据目录及人工快照，`$corrections` 指向上一轮导出的 Panda 示范，`$probes` 指向上一轮的八分片物理分支，`$out` 指向输出目录。

```powershell
& $py audit_data.py --data-root $data --human-snapshot $snapshot --corrections $corrections --output "$out/data_audit.json"
& $py train_rankers.py --upstream $upstream --probes $probes --root $out
& ./Run-Evaluation.ps1 -Python $py -Upstream $upstream -Root $out
& $py summarize_rankers.py --root $out --split development
& $py plot_results.py --root $out --output $out
```

训练产物为 `raw.pt` 和 `clean.pt`，SHA-256 见 `weights.json`。训练清单含原始分支档案的哈希。名单 `labels.json` 可追溯到场景、动作起点和候选编号。若 `selection.json` 选择了清洗组，给评测和汇总命令加上 `confirmation` 对应的阶段参数，在预留初态上验证。完整统计脚本会复算所有回合的成功判据并检查同初态、同触发位置、同触发前轨迹。


追加三种子离线重标对照可运行以下命令。

```powershell
& $py compare_relabel.py --root $out
```

[本机实验报告](results/2026-11-30/推T数据质量与清洗实验报告.md)
