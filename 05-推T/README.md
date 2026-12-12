# 05-推T：2D / Panda 3D 与扩展恢复

本目录包含推 T 任务的 2D/3D 策略训练评测代码、基础仿真接口、主线 `Route A v3` 与扩展二恢复实验；完整说明见顶层 [../README.md](../README.md)，依赖见 `requirements.txt`。

## 目录导航

| 目录 | 说明 | 文档 |
| :--- | :--- | :--- |
| `src/` / `scripts/` | `ACT++ v2` 与 `Diffusion Policy` 模型、2D/Panda 闭环评测及清单审计脚本 | — |
| `source/` | Panda 3D 推 T 物理仿真封装（`robosuite_pusht.py`）与 MuJoCo XML 资产 | [source/README.md](source/README.md) |
| `data/` | `source.json`（166/20/20 固定划分）及公开/纠偏数据拉取说明 | [data/README.md](data/README.md) |
| `evidence/` | 2D / Panda 20 与多种子对照组实测汇总及校验摘要 | [evidence/README.md](evidence/README.md) |
| `routeA/` | 终版双视角规范化视觉 `Route A v3 (82k)` 代码、配置与百局实测证据 | [routeA/README.md](routeA/README.md) |
| `extension/` | 扩展二规则对照与 `MLP+GRU` 重摆恢复 / 多时点换推点（`neural_recovery/`） | [extension/README.md](extension/README.md) |

## 常用验证与评测命令（在当前目录执行）

```bash
python scripts/verify_delivery.py
python scripts/eval_2d.py --checkpoint <ckpt.pt> --policy-type act_plus --output-dir <out_dir> --trace-gz <traces.jsonl.gz>
python scripts/eval_panda.py --checkpoint <ckpt.pt> --policy-type act_plus --output-json <out.json> --trace-gz <traces.jsonl.gz>
```

> 主线 `Route A v3 (82k)` 与 50k 基线权重下载及 SHA-256 校验见 [../weights/README.md](../weights/README.md)。
