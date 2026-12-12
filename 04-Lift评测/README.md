# Lift 闭环评测（Task 4）

本目录包含 Lift 任务的指标审计、单/多种子闭环复验脚本与统计结果。实验协议见 [PROTOCOL.md](PROTOCOL.md)，进阶双臂随机朝向抓取与 `State-ACT` 位于 [advanced/README.md](advanced/README.md)。

## 快速验收与单元测试

```powershell
python -m unittest discover -s tests -v
```

> 单模型快速闭环验证请直接运行 `03-ACT/scripts/evaluate.py`（命令见顶层 [README.md](../README.md)）。下文 `audit_handoff.py`、`Run-Task4.ps1` 与 `analyze_reproduction.py` 面向**完整五种子归档包**（需全部 10 个训练权重与原始 `handoff_files.json`）。

## 五种子归档包批处理复验入口

- 审计交接包清单与轨迹指标：`python scripts/audit_handoff.py --project <task3_root> --output <out_dir>/handoff_audit.json`
- 闭环复验（建议全英文路径）：`powershell -File Run-Task4.ps1 -Python <python_exe> -Task3Root <task3_root> -Output <out_dir> -Resume`
- 汇总生成报告与图表：`python scripts/analyze_reproduction.py --project <task3_root> --runs <out_dir> --output <report_dir>`
- 主要结果已归档至 `results/2026-11-15/`（`评测报告.md`、`handoff_audit.json`、`trajectory_metric_audit.json` 与逐局 CSV）。
