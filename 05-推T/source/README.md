# `05-推T/source/` 目录说明

- **主仿真环境模块（现役依赖）**：`robosuite_pusht.py` 与 `robosuite_assets/`（`panda_push_tool.xml`、`tee.xml`）共同构成 Panda 3D 推 T 物理仿真环境，由 `ACT++ v2`、`Route A`（`src/panda_env.py`）与扩展实验直接导入调用。
- **早期基线脚本（历史归档）**：`pusht_act.py`、`reference_act.py`、`finish_reference_act.py`、`train_reference_act.py` 等为早期在 2D 上复现公开推 T 基线并与上游代码（`act-pusht-main` / `mini_wam` / `Task3-合并交接`）联调时的过程脚本，依赖未随仓库打包的早期外部工作目录。正式复现主线与 `Route A v3` 请按顶层 `README.md` 与 `routeA/README.md` 执行 `scripts/eval_2d.py` 与 `scripts/eval_panda.py`。
