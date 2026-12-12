# Panda 推 T 扩展实验（`extension/`）

本目录收录推 T 的规则对比与神经网络重摆恢复扩展；分组与计分规则见 [PROTOCOL.md](PROTOCOL.md)。

- **报告扩展二主实验（重摆 `MLP+GRU` 动态加权与第 22/34/46 步换推点）**：见 [neural_recovery/README.md](neural_recovery/README.md) 与 [neural_recovery/contact_guard_100/README.md](neural_recovery/contact_guard_100/README.md)（含全部轻量权重及内置 `./simulator` 底座）。
- **先导 50k 规则基线与接触纠偏实验（`guard/`、`stall/`、`contact/`、`direction/`、`cleaning/`、`recontact/` 等）**：基于 50k `ACT++ v2` 运行；其 `best.pt`（SHA-256 `45b9d1d4...`）见 [../../weights/README.md](../../weights/README.md) 的 GitHub Release `v1.0-final` 下载说明，上级目录 `../` 已提供 `source/robosuite_pusht.py` 与 `src/`（其中 `contact/probe_contacts.py` 直接导入 `direction/experiment.py`；另请注意 `stall/evaluate_stall.py` 确认集模式会校验合包前的原始 `source_sha256`，仅在原双分包环境或对齐对应源文件版本时通过）。

## 50k 规则基线运行示例（PowerShell）

```powershell
& $py evaluate.py --upstream $upstream --output "$out/reproduction/shard0" --split reproduction --conditions fixed4
& $py evaluate.py --upstream $upstream --output "$out/dev/shard0" --split dev --conditions fixed4 fixed1 adaptive
& $py summarize.py "$out/dev" --output "$out/dev_summary.json" --freeze "$out/selection.json"

$selected = (Get-Content "$out/selection.json" -Raw | ConvertFrom-Json).selected
& $py evaluate.py --upstream $upstream --output "$out/test/shard0" --split test --conditions fixed4 $selected --test-selection "$out/selection.json"
& $py summarize.py "$out/test" --output "$out/test_summary.json" --selection "$out/selection.json"
```
