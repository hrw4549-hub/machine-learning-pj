# 推 T 扩展二原始复验补充材料

复验比较原学习加权和多时点换推点加风险过滤。重摆后在第 22、34、46 步判断，收益门槛为 0.12，每档在同一批 100 局上配对，重摆和评测预算相同。

| 剩余步数 | 策略 | 终态 ≥90% | 终态 ≥95% | 平均末步覆盖率 |
| --- | --- | ---: | ---: | ---: |
| 150 | 原学习加权 | 73/100 | 47/100 | 87.74% |
| 150 | 多时点换推点加风险过滤 | 75/100 | 47/100 | 88.05% |
| 90 | 原学习加权 | 22/100 | 12/100 | 69.44% |
| 90 | 多时点换推点加风险过滤 | 20/100 | 11/100 | 72.01% |

终态达标要求最后连续 10 步均达到阈值。平均末步覆盖率使用每局最后一步的覆盖率。表 9 对应另一批初态和策略对照。扩展二作为独立复验记录，部署配置沿用原学习加权。

## 原始文件

以下结果及权重路径相对于 `work/task5-independent-act/`。

- `contact_guard_100/paired.json` 为实验原始汇总。两档的实际入选和排除种子分别位于 `audit["150"]` 和 `audit["90"]`。
- `contact_guard_100/protocol.json` 为原始冻结协议，含决策时点、收益门槛、候选种子起点、采样配额和 SHA-256。
- `contact_guard_100/reset150-*.json.gz` 与 `reset210-*.json.gz` 是原始逐局覆盖记录，共 16 个分片。文件名中的数字是重摆时刻，依次对应剩 150 步和剩 90 步。每个已采用的换点分支保留其决策步数和之后的覆盖轨迹，未采用的局复用原策略轨迹。
- `contact_guard_100/seeds_by_stratum.json` 从原始分片提取，列出每层候选种子区间、最后扫描种子、实际入选和排除种子。剩 150 步从 951000 起，剩 90 步从 952000 起，每档 8 层，每层候选区间为起点加 64×层号至该值加 63（含端点）。按种子顺序取前四层各 13 局、后四层各 12 局安全重摆场景。两档均实际筛除 39 局。
- `contact_timing_guard/head.pt` 为冻结的多时点退步风险过滤头，`selection.json` 为选型记录。`contact_transfer/head.pt` 为配套的旧换点收益评分权重。原 MLP、GRU、停推、学习加权与共享开场的权重一并附上。
- `code/evaluate_contact_guard_100.py` 为原始复验入口。`code/contact_timing.py` 定义第 22、34、46 步决策，`code/contact_timing_guard.py` 实现风险过滤。`code/rescue_head.py` 由历史模块间接导入，扩展二的实际决策时点来自 `contact_timing.AGES`。

## 复算与重跑

从本目录运行，沿用神经网络交付包的 Python 环境（PyTorch 2.6.0、MuJoCo 3.2.7、robosuite 1.5.1）。附带匹配冻结协议的仿真代码与权重。先用以下命令核对协议，并从 16 个原始分片复算 `paired.json`。

```powershell
python code/evaluate_contact_guard_100.py freeze --runs work/task5-independent-act --simulator simulator
python code/evaluate_contact_guard_100.py summarize --runs work/task5-independent-act --simulator simulator
```

全量重跑时另解压一份作工作副本，先将副本的 `work/task5-independent-act/contact_guard_100/reset*.json.gz` 移至备份目录，保留 `protocol.json`。采集入口会跳过已经存在的分片。

```powershell
foreach ($boundary in 150, 210) {
    foreach ($stratum in 0..7) {
        python code/evaluate_contact_guard_100.py collect --runs work/task5-independent-act --simulator simulator --boundary $boundary --stratum $stratum
        if ($LASTEXITCODE -ne 0) { throw "采集失败，重摆时刻 $boundary，分层 $stratum" }
    }
}
python code/evaluate_contact_guard_100.py summarize --runs work/task5-independent-act --simulator simulator
```
