# 沪深 300 周度排序 · 多任务 Transformer 与 XGBoost

**中文摘要**　模型从每只股票的历史日线中提取时序特征，再用跨股票注意力比较同日表现。XGBoost 为每只股票重新打分，最终输出至多 5 只股票及其权重。历史实验中，20 日窗口的平均验证分最高。

**Abstract**　A PyTorch Transformer encodes daily price and volume histories and compares CSI 300 stocks through cross-sectional attention. XGBoost reranks the stocks to form a weekly portfolio of up to five holdings. In nine historical model-selection runs, the 20-day lookback had the highest mean validation score.

**个人工作**　我在 2026 年 THU 大数据挑战赛中设计并比较了 GRU、Transformer、树模型和两阶段排序方案，也尝试用 [Chronos-T5](code/src/chronos/train.py) 做零样本预测。编码使用了 Codex 辅助。团队最终提交采用队友调参的版本。

[模型实现](code/src/model.py#L124-L178) · [九次实验记录](validation/README.md) · [推理与时间验证](docs/method.md) · [工程运行指南](https://github.com/MISAKI2636/Quantitative-Stock-Forecasting-hs300/blob/master/GUIDE.md)

## 实验结果 · 回看窗口与随机种子

![九次历史验证的分数热图。20 日窗口在种子 42 和 3407 下领先，40 日窗口在种子 2024 下领先。](docs/figures/window-scores.png)

**20 日窗口的均分最高，40 日窗口的波动最小。** 种子 2024 下，40 日窗口比 20 日窗口高 0.009887。三组实验都保留各自最佳轮次的分数，收益裁剪边界也会随训练样本变化，因此仅凭这组记录难以分离窗口长度的影响。

<details>
<summary>分数汇总与评估范围</summary>

| 历史回看窗口 | 最佳验证分的均值 | 三次得分极差 | 同一种子下领先次数 |
|---|---:|---:|---:|
| 20 日 | **0.029477** | 0.021815 | 2 / 3 |
| 40 日 | 0.024462 | **0.014408** | 1 / 3 |
| 60 日 | 0.014639 | 0.024977 | 0 / 3 |

[九份原始记录与复算代码](validation/README.md)来自历史 Transformer 调参实验。选模指标为 `submission_score`。默认开发版使用 60 日窗口，表中分数不能用于推断该版本的独立测试表现或团队比赛排名。

</details>

## 技术方案 · 时序编码与截面排序

| 步骤 | 实现 |
|---|---|
| 构造样本 | [数据接口](code/src/data_provider.py)按日期对齐股票。默认使用 60 日窗口，输入张量的四个维度依次为批次、股票、时间和特征。 |
| 联合训练 | [StockTransformer](code/src/model.py)先沿时间轴编码，再融合股票 ID 和同日其他股票的信息。[多任务损失](code/src/train.py#L203-L242)同时监督排序、收益回归和头部分类。 |
| 批量推理 | [推理代码](code/src/improved_pipeline.py#L1264-L1395)缓存各股票的特征序列，按日期取窗口。[默认配置](code/src/config.py)将排序、收益、头部分类的截面分位按 0.60、0.25、0.15 融合。 |
| 二次排序 | [滚动验证](code/src/improved_pipeline.py#L1623-L1664)先计算树模型预测和融合分，再按第一阶段排名将每日候选限制在 150 只以内。[输出模块](code/src/improved_pipeline.py#L1888-L1906)生成股票代码与权重。 |

开发版默认配置为 8 折滚动验证，每折验证 5 个交易日，训练与验证之间留出 5 个交易日。第一阶段模型的训练截止日会影响第二阶段评估，具体见[时间切分与泄漏风险](docs/method.md)。

### Chronos 零样本预测

[Chronos-T5 Small](code/src/chronos/train.py) 直接使用预训练权重。每只股票最多取 256 个开盘价，每批处理 32 条序列。模型对未来 5 步采样 20 次，再用第 1 步与第 5 步的中位数估算区间变化。该实验没有与上表同口径的验证分。

## 代码结构

| 路径 | 职责 |
|---|---|
| [code/src/model.py](code/src/model.py) · [train.py](code/src/train.py) | 模型结构、联合损失、训练与验证 |
| [code/src/predict.py](code/src/predict.py) · [improved_pipeline.py](code/src/improved_pipeline.py) | 序列推理、分数融合、树模型重排与组合输出 |
| [code/src/chronos](code/src/chronos) · [gru_lstm_patchtst](code/src/gru_lstm_patchtst) | 预训练时序模型与早期序列方案 |
| [validation/records](validation/records) · [docs/method.md](docs/method.md) | 原始选模分数、时间切分和前向验证 |

[GRU、LSTM 与 PatchTST](code/src/gru_lstm_patchtst) · [GRU 与树模型](code/src/gru_xgboost_rank/train_rank.py) · [LSTM 与树模型](code/src/lstm_xgboost/train_lstm_pipeline.py) · [赛方基线](code/src/baseline) · [完整版本索引](VERSIONS.md)

## 技术栈

- **模型训练**　PyTorch、CUDA、自动混合精度（AMP）、TensorBoardX。
- **特征与排序**　pandas、NumPy、TA-Lib、scikit-learn、XGBoost。
- **零样本推理**　Amazon Chronos-T5 Small，单独使用 `chronos-forecasting`。

## 本地验证

- **仅用 Python 标准库**　[复算历史均值、极差与领先次数](validation/README.md#复算九份记录)。
- **CPU 与 PyTorch**　[用合成数据检查三个输出头和填充掩码](docs/method.md#cpu-前向验证)，无需行情或预训练权重。
- **完整训练**　按[数据说明](data/README.md)准备 `data/train.csv`。默认训练需要 CUDA，另需安装 XGBoost 和 tabulate。完整步骤和脚本行为见[运行条件](docs/method.md#运行条件)。

基线来自 THU-BDC2026-main，Chronos 分支使用 Amazon Chronos。仓库保留个人实验代码与部分选模记录，行情、模型权重和团队提交包未随仓库发布。
