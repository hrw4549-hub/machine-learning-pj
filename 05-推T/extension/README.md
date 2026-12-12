# Panda 推 T 后续实验

实验从队友的 Task 5 原版仿真和 Improved Delivery 的 50k ACT++ v2 继续。具体分组、选择与计分规则见 [PROTOCOL.md](PROTOCOL.md)。

## 运行

将 `PJ7_Task5.zip` 解包，使 `PJ7_Task5/` 和 `PJ7_Task5_Improved_Delivery/` 位于同一父目录下。评测直接加载第二份包的 `src/` 和 `best.pt`，并由它导入第一份包里的 `code/source/robosuite_pusht.py` 与两个 MuJoCo XML 文件。目录入口和 Python 环境建议使用英文路径。程序核对 50k 权重的 SHA-256。两份原始交付可以只读。

本机采用第四部分的现有环境。核心依赖为 Python 3.9.21、torch 2.6.0+cu126、torchvision 0.21.0+cu126、robosuite 1.5.1、MuJoCo 3.2.7、NumPy 1.26.4、SciPy 1.13.1 和 OpenCV 4.11.0.86。此入口仅运行 Panda，无需二维 gym-pusht、Diffusion Policy 或训练数据。GPU 仅用于策略推理。

在当前目录以 PowerShell 运行，按实际机器填写 `$py`、`$upstream`、`$out`：

```powershell
& $py evaluate.py --upstream $upstream --output "$out/reproduction/shard0" --split reproduction --conditions fixed4
& $py evaluate.py --upstream $upstream --output "$out/dev/shard0" --split dev --conditions fixed4 fixed1 adaptive
& $py summarize.py "$out/dev" --output "$out/dev_summary.json" --freeze "$out/selection.json"
```

若未生成 `selection.json`，在同一开发集验证限速与原位保持。每个分片需对应唯一的 `--shard`（从 0 开始）及一致的 `--shards` 总数，输出使用 `shard0`、`shard1` 等不同子目录。相同配置可重跑并跳过已完整归档的回合。若代码或配置发生变化，改用新输出目录。

本次补充试验使用以下命令。先运行评测，再生成选型记录。

```powershell
& $py evaluate.py --upstream $upstream --output "$out/dev-cap/shard0" --split dev --conditions fixed4_cap fixed1_cap adaptive_cap
& $py summarize.py "$out/dev" "$out/dev-cap" --output "$out/dev_all_summary.json"
& $py evaluate.py --upstream $upstream --output "$out/dev-settle/shard0" --split dev --conditions fixed4 fixed4_settle
& $py summarize.py "$out/dev-settle" --output "$out/dev_settle_summary.json" --freeze "$out/selection.json"
& $py audit_controls.py --dev "$out/dev" --caps "$out/dev-cap" --settle "$out/dev-settle" --output "$out/controller_audit.json"
```

生成选型记录后，执行确认集。

```powershell
$selected = (Get-Content "$out/selection.json" -Raw | ConvertFrom-Json).selected
& $py evaluate.py --upstream $upstream --output "$out/test/shard0" --split test --conditions fixed4 $selected --test-selection "$out/selection.json"
& $py summarize.py "$out/test" --output "$out/test_summary.json" --selection "$out/selection.json"
```

每回合是一个 `.json.gz` 文件，含 300 步轨迹和初态。汇总脚本由原始覆盖率重算所有成功判据，并验证同场景各组初态相同。首次完整保持步数采用同一初态双方均成功的回合计算差值。墙钟速度会受并行负载影响，主要以每回合策略查询数衡量推理开销。
