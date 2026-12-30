# 沪深 300 周度排序 · Transformer + 四头 XGBoost

**从时序建模到周度组合，把模型、训练、推理、评分与实验记录统一在一个项目中。** 当前实现采用 New 开发版：60 日时序窗口、K 线与因子注意力、200 只候选和四头 XGBoost 重排。

本仓承接原 `Quantitative-Stock-Forecasting-hs300` 的工程入口与历史实现，是 HS300 的统一维护入口。[双仓文件对照](MIGRATION.md) · [New 源文件核对](docs/new-source-files.tsv)

**个人工作**　我在 2026 年 THU 大数据挑战赛中设计并比较了 GRU、Transformer、树模型和两阶段排序方案，也尝试用 [Chronos-T5](code/src/chronos/train.py) 做零样本预测。编码使用了 Codex 辅助。团队最终提交采用队友调参的版本。

[New 结果与得分](docs/results/new-results.md) · [模型实现](code/src/model.py) · [训练和推理](GUIDE.md) · [评分器](test/score_self.py) · [完整版本索引](VERSIONS.md)

## 本地评分 · 历史默认组合得分 0.150657

![New 历史默认组合在 2026-06-15 至 06-19 的本地得分为 0.150657，附其他权重与三个测试周的完整对照。](docs/figures/new-weekly-scores.png)

**New 目录保存的历史默认组合，在 2026-06-15 至 06-19 的本地得分为 0.15065719531615607。** 对应权重为 `[0.4, 0.3, 0.2, 0.1, 0]`，训练区间截至 2026-06-12。同周四种权重和三个测试周均保留，图中数值来自原始记录。该记录对应历史配置，未据此认定当前模型或团队比赛最终成绩。[原始摘录与精确数值](docs/results/new-results.md)

## New 十折验证 · 纯回归头平均窗口收益 2.57%

![New 十二种 Stage2 融合方案的十折平均窗口收益，纯回归头为 2.57%。](docs/figures/rank-attention.png)

**按平均窗口收益选中 `regression_only+softmax_top5`。** 其平均窗口收益为 2.57%，最差窗口为 −7.73%，正收益窗口占比 70%；排序头与门控头在这批实验中未超过纯回归头。摘要中 `final_score=0.017298`，`portfolio_cumulative_return=0.162152`，两者均与上方历史本地分独立记录。上游权重缺逐折训练截止日，折外性尚未确认。[十二行完整数据](docs/results/stage2-summary.tsv) · [指标说明](docs/results/new-results.md)

## 跨周对照 · 单周领先配置在下一周发生变化

[两周配对实验](docs/results/walk-forward.md#二跨周排名首周领先组次周降至并列第-50)包含 63 组双周有效配置。首周并列第一的三组配置次周并列第 50，次周并列第一的三组首周并列第 32。名次是在本地配置之间比较，展示模型选择对测试窗口的敏感性。

历史材料集中保留：[跨周排名图](docs/figures/hs300-ranks.png) · [旧工程十组实验](docs/results/legacy-tradeoff.md) · [九次窗口选模](validation/README.md)。

## 技术方案 · 时序编码、截面排序与因子注意力

输入张量形状为 `[B, N, T, F]`：B 个决策日样本，每个样本 N 只股票，每只股票 T 天历史、每天 F 个特征。Stage1 沿时间轴编码再跨股票比较，生成上游分数；Stage2 用带市场状态门的因子注意力特征重排。

| 步骤 | 实现 |
|---|---|
| 构造样本 | [数据接口](code/src/data_provider.py) 按日期对齐股票。默认 60 日窗口，输入张量四维依次为批次、股票、时间和特征。 |
| Stage1 编码 | [StockTransformer](code/src/model.py) 用 [K 线形态注意力](code/src/model.py)、时间注意力池化和[跨股票注意力](code/src/model.py)编码，多任务损失同时监督排序、收益和头部分类。 |
| 候选筛选 | [候选池](code/src/improved_pipeline.py) 在 Stage2 打分后按上游分数限制至 200 只，可叠加拥挤度惩罚与[事件覆盖](code/src/improved_pipeline.py)。 |
| Stage2 因子注意力 | [add_factor_attention_features](code/src/improved_pipeline.py) 用动量、反转、防御三个因子专家和随行情状态变化的门控，避免 O(N²) 两两矩阵。 |
| 四头重排 | [fit_model_bundle](code/src/improved_pipeline.py) 训练排序、回撤门、位置、回归四个 XGBoost 头，57 个 `lean_stage1_raw` 特征。 |
| 滚动验证 | [run_walk_forward](code/src/improved_pipeline.py) 十折、`fold_step=15`，把验证周分散到不同行情区间，按 `portfolio_return` 选型。 |
| 组合输出 | [write_latest_result](code/src/improved_pipeline.py) 生成至多 5 行股票代码与权重。 |

默认 `stage2_model_heads=['rank','gate','pos','reg']`，候选上限 `candidate_size=200`。第一阶段模型的训练截止日会影响第二阶段评估，具体见[时间切分与泄漏风险](docs/method.md#时间切分与泄漏风险)。

### Chronos 零样本预测

[Chronos-T5 Small](code/src/chronos/train.py) 直接使用预训练权重。每只股票最多取 256 个开盘价，每批处理 32 条序列。模型对未来 5 步采样 20 次，再用第 1 步与第 5 步的中位数估算区间变化。该实验没有与上表同口径的验证分，不混入其他比较表。

## 代码结构

| 路径 | 职责 |
|---|---|
| [code/src/model.py](code/src/model.py) · [train.py](code/src/train.py) | Stage1 模型结构、联合损失、训练与验证 |
| [code/src/improved_pipeline.py](code/src/improved_pipeline.py) · [config.py](code/src/config.py) | Stage2 因子注意力、四头重排、滚动验证与组合输出 |
| [code/src/event_overlay_model.py](code/src/event_overlay_model.py) · [tune_stage2.py](code/src/tune_stage2.py) · [tune_stage2_conservative.py](code/src/tune_stage2_conservative.py) | 盘中事件覆盖与 Stage2 超参搜索 |
| [code/src/chronos](code/src/chronos) · [gru_lstm_patchtst](code/src/gru_lstm_patchtst) | 预训练时序模型与早期序列方案 |
| [docs/results](docs/results/walk-forward.md) · [validation/records](validation/records) | 滚动验证、跨周排名与原始选模分数 |
| [docs/method.md](docs/method.md) · [GUIDE.md](GUIDE.md) | 时间切分、前向验证与运行步骤 |

[GRU、LSTM 与 PatchTST](code/src/gru_lstm_patchtst) · [GRU 与树模型](code/src/gru_xgboost_rank/train_rank.py) · [LSTM 与树模型](code/src/lstm_xgboost/train_lstm_pipeline.py) · [赛方基线](code/src/baseline) · [完整版本索引](VERSIONS.md) · [迁移清单](MIGRATION.md)

## 技术栈

- **模型训练**　PyTorch、CUDA、自动混合精度（AMP）、XGBoost。
- **特征与排序**　pandas、NumPy、TA-Lib、scikit-learn。
- **零样本推理**　Amazon Chronos-T5 Small，单独使用 `chronos-forecasting`。

## 本地验证

- **仅用 Python 标准库**　[复算九份记录](validation/README.md#复算九份记录)；[跨周排名与绘图](docs/results/walk-forward.md#复算与离线重画)另需 Matplotlib。
- **CPU 与 PyTorch**　[用合成数据检查三个输出头和填充掩码](docs/method.md#cpu-前向验证)，无需行情或预训练权重。
- **完整训练**　按[数据说明](data/README.md) 准备 `data/train.csv`。默认训练需要 CUDA，另需安装 XGBoost 和 tabulate。完整步骤和脚本行为见[运行指南](GUIDE.md)。

基线来自 THU-BDC2026-main，Chronos 分支使用 Amazon Chronos。仓库保留个人实验代码与部分选模记录，行情、模型权重和团队提交包未随仓库发布。
