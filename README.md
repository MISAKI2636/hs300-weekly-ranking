# 沪深 300 周度排序 · 多任务 Transformer 与 XGBoost

每周从沪深 300 成分股中选出至多 5 只股票并分配权重。PyTorch 模型先从每只股票的历史走势提取特征，再用跨股票注意力比较同日表现。第二阶段由 XGBoost 重新打分，生成组合。

**个人工作**　我在 2026 年 THU 大数据挑战赛中设计并比较了 GRU、Transformer、树模型和两阶段排序方案，也尝试用 [Chronos-T5](code/src/chronos/train.py) 做零样本预测。编码使用了 Codex 辅助。团队最终提交采用队友调参的版本。

[模型实现](code/src/model.py#L124-L178) · [九次实验记录](validation/README.md) · [推理与时间验证](docs/method.md) · [工程运行指南](https://github.com/MISAKI2636/Quantitative-Stock-Forecasting-hs300/blob/master/GUIDE.md)

## 回看窗口实验

**20 日窗口在三个随机种子中两次领先，40 日窗口的分数波动最小。** 在种子 2024 下，40 日窗口反超 20 日窗口，分差为 0.009887。

| 历史回看窗口 | 最佳验证分的均值 | 三次得分极差 | 同一种子下领先次数 |
|---|---:|---:|---:|
| 20 日 | **0.029477** | 0.021815 | 2 / 3 |
| 40 日 | 0.024462 | **0.014408** | 1 / 3 |
| 60 日 | 0.014639 | 0.024977 | 0 / 3 |

[原始记录与复算代码](validation/README.md)来自历史 Transformer 调参实验。每次训练按 `submission_score` 选取最佳轮次，且收益裁剪边界会随训练样本变化。表中分数只用于比较这九次选模记录，无法据此判断独立测试表现或比赛排名。

## 从日线到组合

| 步骤 | 实现 |
|---|---|
| 构造样本 | [数据接口](code/src/data_provider.py)按日期对齐股票。默认使用 60 日窗口，输入张量的四个维度依次为批次、股票、时间和特征。 |
| 联合训练 | [StockTransformer](code/src/model.py)先沿时间轴编码，再融合股票 ID 和同日其他股票的信息。[多任务损失](code/src/train.py#L203-L242)同时监督排序、收益回归和头部分类。 |
| 批量推理 | [推理代码](code/src/improved_pipeline.py#L1264-L1395)缓存各股票的特征序列，按日期取窗口。[默认配置](code/src/config.py)将排序、收益、头部分类的截面分位按 0.60、0.25、0.15 融合。 |
| 二次排序 | [滚动验证](code/src/improved_pipeline.py#L1623-L1664)先计算树模型预测和融合分，再按第一阶段排名将每日候选限制在 150 只以内。[输出模块](code/src/improved_pipeline.py#L1888-L1906)生成股票代码与权重。 |

默认开发版计划做 8 折时间验证，每折验证 5 个交易日，训练与验证之间留出 5 个交易日。第一阶段模型的训练截止日会影响第二阶段评估，具体见[时间切分与泄漏风险](docs/method.md)。

## 本地验证

- **仅用 Python 标准库**　[复算历史均值、极差与领先次数](validation/README.md#复算九份记录)。
- **CPU 与 PyTorch**　[用合成数据检查三个输出头和填充掩码](docs/method.md#cpu-前向验证)，无需行情或预训练权重。
- **完整训练**　按[数据说明](data/README.md)准备 `data/train.csv`。默认训练需要 CUDA，另需安装 XGBoost 和 tabulate。完整步骤和脚本行为见[运行条件](docs/method.md#运行条件)。

## 其他实验

[Chronos-T5 Small](code/src/chronos/train.py) 直接使用预训练权重。每只股票最多取 256 个开盘价，每批处理 32 条序列。模型对未来 5 步采样 20 次，再用第 1 步与第 5 步的中位数估算区间变化。该实验没有与上表同口径的验证分。

[GRU、LSTM 与 PatchTST](code/src/gru_lstm_patchtst) · [GRU 与树模型](code/src/gru_xgboost_rank/train_rank.py) · [LSTM 与树模型](code/src/lstm_xgboost/train_lstm_pipeline.py) · [赛方基线](code/src/baseline) · [完整版本索引](VERSIONS.md)

基线来自 THU-BDC2026-main，Chronos 分支使用 Amazon Chronos。仓库保留个人实验代码与部分选模记录，行情、模型权重和团队提交包未随仓库发布。
