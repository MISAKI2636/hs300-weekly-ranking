# 沪深 300 周度选股与排序｜CSI 300 Weekly Stock Ranking

**2026 年大数据挑战赛 · 团队项目**　`Python` · `PyTorch` · `Transformer` · `XGBoost` · `Learning to Rank`

[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-EE4C2C?logo=pytorch&logoColor=white)]()
[![Framework](https://img.shields.io/badge/Framework-Transformer%20%2B%20XGBoost-blue)]()

每周从沪深 300 股票池中选出最多 **5 只股票**并分配权重。默认采用「**Transformer 时序编码 + XGBoost 二次排序**」的两阶段方案：先用 Transformer 分析过去 60 个交易日的量价变化为每只股票打分，再用 XGBoost 对候选股票重新排序，最后输出组合权重。

---

## 项目简介

本仓库实现了一套面向 **沪深 300 周度横截面选股** 的完整方案。对每个预测日 T，训练代码先计算每只股票从 T+1 开盘到 T+5 开盘的收益率，再对同一批股票排序，从而同时学习**收益率的大小**与**股票之间的相对名次**。

**我的工作**：我参与方案设计与实验对比，重点考察了两种选股路线——① 用 GRU / LSTM 提取个股时序特征，再交给树模型打分；② 基于赛方 Transformer 直接学习股票间的相对次序，再对候选股二次排序。编码过程使用了 AI 辅助，队友在提交比赛方案前继续调参。

> *A two-stage pipeline for weekly CSI 300 stock selection: a Transformer scores stocks from 60 days of price-volume data, and XGBoost re-ranks the candidates before portfolio weighting.*

---

<details>
<summary>技术方案、实验结果与代码结构（点击展开）</summary>

## 技术方案：从 60 个交易日行情到 5 只股票

| 环节 | 默认实现 | 对应代码 |
|---|---|---|
| 量价特征 | 计算动量、波动率、成交量等特征，按交易日对股票做横截面标准化 | [特征构造](code/src/utils.py) · [标准化](code/src/feature_scaler.py) |
| 时序建模 | Transformer 读取 60 日序列，融合股票 ID 嵌入，通过跨股票注意力比较同日股票 | [模型](code/src/model.py) · [训练](code/src/train.py) |
| 多任务打分 | 同时学习相对排序、收益率和能否进入前 10 名；推理时三路输出转百分位排名，按 60% / 25% / 15% 加权 | [分数融合](code/src/predict.py) · [配置](code/src/config.py) |
| 二次排序 | XGBoost 按日期分组学习股票间次序，同时估计收益、上涨概率与满足回撤等条件的概率；对第一阶段前 150 名重新排序 | [二阶段模型](code/src/improved_pipeline.py#L561) · [候选筛选](code/src/improved_pipeline.py#L1021) |
| 组合输出 | 比较波动率调整、线性、Softmax 三种权重方案，输出股票代码与权重，校验股票数 ≤ 5 且权重和为 1 | [权重计算](code/src/improved_pipeline.py#L1490) · [输出校验](code/src/improved_pipeline.py#L1799) |

[赛方基线](code/src/baseline/model.py) 已包含时序编码与跨股票注意力；当前开发版额外加入了股票 ID 嵌入、收益率回归和前 10 名分类任务。第二阶段把第一阶段的分数及其衍生特征与原始行情一起送入树模型。

---

## 实验结果

**更长的历史窗口并不必然带来更高的验证分。** 在早期版本的 9 次训练中，20 日配置在种子 42 与 3407 下得分最高，40 日配置在种子 2024 下得分最高；各组收益裁剪设置不同，无法把分差单独归因于窗口长度。

| 历史窗口 | 种子 42 | 种子 2024 | 种子 3407 |
|---|---:|---:|---:|
| 20 日 | **0.040093** | 0.018278 | **0.030060** |
| 40 日 | 0.029815 | **0.028165** | 0.015407 |
| 60 日 | 0.027742 | 0.002765 | 0.013409 |

上表为[早期调参版](code/src/transformer_tuning/train.py#L243)每次训练的最佳验证分 `submission_score`（先取模型排名前 5 的股票，再对其收益率标签求平均，详见[九份原始记录](validation/README.md)）。**这些是选模记录，不代表实际收益，也不能作为当前两阶段模型的样本外表现。**

当前版本的[二阶段滚动验证](code/src/improved_pipeline.py#L1623)默认最多划分 8 折，每折验证 5 个交易日，训练与验证之间留出 5 个交易日，比较 12 种评分方案与 3 种权重方法。

**仍需排除的风险**：默认流程用同一份 Transformer 权重回算历史分数，如果模型训练时已见过验证周的数据，二阶段的时间间隔也无法消除信息泄漏。严格评估时应逐期用当时可用的数据训练第一阶段，并把独立生成的历史分数通过 `stage1_score_path` 传入。

---

## 代码结构

```text
hs300-weekly-ranking/
├── code/src/                     # 最终开发版代码
│   ├── train.py                  #   第一阶段 Transformer 训练入口
│   ├── improved_pipeline.py      #   二阶段：滚动验证 + XGBoost + 组合输出
│   ├── predict.py · model.py     #   打分、分数融合与模型定义
│   ├── config.py · utils.py      #   配置与特征工程
│   ├── data_provider.py          #   数据加载
│   ├── feature_scaler.py         #   横截面标准化
│   ├── baseline/                 #   赛方基线
│   ├── transformer_master/       #   Transformer 主分支
│   ├── transformer_tuning/       #   调参版
│   ├── gru_xgboost/ · gru_xgboost_rank/ · lstm_xgboost/ · chronos/ · gru_lstm_patchtst/
│   │                             #   各时序模型实验分支
│   └── scripts/                  #   数据获取 / 切分 / 格式转换等辅助脚本
├── environments/                 # 各模型独立的 Docker / uv 环境
├── test/                         # 赛方评测工具与自测脚本
├── validation/records/           # 历史窗口 × 随机种子的验证记录
├── data/README.md                # 行情字段与数据准备说明
├── VERSIONS.md                   # 版本与原文件对照表
├── run_backtest*.py              # 回测入口
├── historical_backtest_external.py
└── pyproject.toml · uv.lock · Dockerfile   # 依赖与环境
```

> 仓库保留比赛开发代码，未附行情、模型权重与最终提交包。默认版本位于 `code/src/`，其余实验分支及共用文件见 [VERSIONS.md](VERSIONS.md)。

</details>

---

## 快速开始

1. 按 [pyproject.toml](pyproject.toml) 准备 Python 3.10–3.12 与项目依赖，另装 `xgboost`；默认训练配置需要支持 CUDA 的 NVIDIA GPU。
2. 按[行情字段说明](data/README.md)准备有权使用的 `data/train.csv`，股票代码保留前导零。
3. 从仓库根目录依次运行以下命令（第一步训练 Transformer，第二步读取权重、执行滚动验证、训练树模型并生成组合）：

```bash
python code/src/train.py
python code/src/improved_pipeline.py
```

| 输出 | 内容 |
|---|---|
| `output/result.csv` | 最新交易日对应的组合，字段 `stock_id`、`weight` |
| `logs/latest_scores.csv` | 最新交易日的候选股票及评分 |
| `logs/experiment_log.csv`、`logs/experiment_summary.csv` | 各折验证明细与评分、权重方案对比 |

单独运行 [predict.py](code/src/predict.py) 可查看第一阶段的选股结果（写入同一个 `output/result.csv`），比较两阶段结果前请先另存文件。

---

## 技术栈

- **深度学习**：PyTorch、Transformer（跨股票注意力 + 股票 ID 嵌入）、GRU、LSTM、Chronos、PatchTST
- **机器学习**：XGBoost、LightGBM、scikit-learn（Learning to Rank）
- **数据处理**：pandas、ta-lib（技术指标）、akshare / baostock / tushare（行情数据源）
- **工程化**：uv、Docker / docker-compose 环境隔离、滚动验证与多种子实验记录

---

## 其他实验与原始脚本注意事项

<details>
<summary>展开查看</summary>

- **时序模型实验**：[GRU + XGBoost](code/src/gru_xgboost) · [GRU 排序训练](code/src/gru_xgboost_rank) · [LSTM + XGBoost](code/src/lstm_xgboost) · [Chronos](code/src/chronos)
- **比赛入口**：[train.sh](train.sh) 直接调用二阶段；当前 [parse_args()](code/src/improved_pipeline.py#L1998) 从配置读取参数，未解析 [test.sh](test.sh) 传入的命令行开关。仅做推理时需先备齐模型产物，并在 [config.py](code/src/config.py) 的 `improved_pipeline` 中设置 `predict_only=True`。
- **历史版本**：不同版本存在同名模块，请按[文件对照表](VERSIONS.md)在独立副本中恢复；回测脚本可能改写配置，[赛方评测工具](test)会清理临时目录。上游框架、预训练模型与比赛材料按各自条款使用。

</details>
