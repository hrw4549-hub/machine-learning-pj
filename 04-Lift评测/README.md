# Lift 闭环评测

本目录包含任务 4 的独立复验、指标审计与报告生成工具。实验方案见 [PROTOCOL.md](PROTOCOL.md)。模型与仿真代码直接调用任务 3 交接包，不复制修改后的策略实现。

## 准备

将两份任务 3 ZIP 合并解压到同一新目录，得到 `pj7_task3/`、`handoff_files.json`。按照交接包建立独立 Python 3.9.21 / PyTorch 2.6.0+cu126 / robosuite 1.5.1 / MuJoCo 3.2.7 环境。Windows 运行交接包的 `scripts/fix_windows_robosuite.py` 修补离屏渲染。

**MuJoCo 的运行环境和 robosuite 资源路径应只含英文字符。** 本机发现中文路径导致 `Illegal byte sequence`；可将环境放在英文目录，或创建指向原环境的英文路径 junction 后通过其 Python 启动，不要改动模型或数据绕过错误。

本机实际路径仅保存在未提交的运行记录中。下列命令的路径均是占位示例。

## 独立核验

```powershell
python scripts/audit_handoff.py --project D:/PJ7_received/pj7_task3 --output D:/Task4_results/handoff_audit.json
python -m unittest discover -s tests -v
```

第一条核对全部 1,795 个文件和队友 1,900 回合高度轨迹，不构成新增仿真结果。第二条验证指标的阈值、保持与空值边界。

## 闭环复验

```powershell
powershell -File Run-Task4.ps1 -Python D:/PJ7_env/Scripts/python.exe -Task3Root D:/PJ7_received/pj7_task3 -Output D:/Task4_results -Resume
```

输出目录若已有审计文件，首次运行也使用 `-Resume`。脚本将计划保存为 `plan.json`，记录全部尝试及日志；完整作业不重复执行，失败重试另建目录。恢复前核对冻结计划和仿真/策略脚本哈希，拒绝悄然改变实验。默认 GPU 串行执行，860 回合正式实验另加 2 回合联调，耗时以本机实测为准。

## 生成报告

```powershell
python scripts/analyze_reproduction.py --project D:/PJ7_received/pj7_task3 --runs D:/Task4_results --output D:/Task4_report
```

使用同一 Python 环境执行，输出必须是新目录。报告只在全部计划作业完成后生成，含逐回合 CSV、配对比较、消融结果、原结果差异、失败案例、图表与本机闭环视频。统计以训练种子为单位；失败和超时不纳入成功回合平均步数。

HDF5、checkpoint、完整运行日志和视频不提交 Git。`results/` 可保留汇总 CSV/JSON、报告和小图。任务 3 的原测试结果已公开，本次是冻结方案复验；新增执行长度消融仅使用 valid20，不按结果重选正式模型。

