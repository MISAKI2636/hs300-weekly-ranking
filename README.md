# 沪深 300 周度选股 · 从序列建模到截面排序

每周在同一批股票中选出最多五只并分配权重。比赛期间，我沿着两条思路反复试验。一条是先用 GRU 或 LSTM 表达单只股票的量价序列，再接树模型。另一条从赛方的 Transformer 出发，把股票之间的相对次序直接放进训练目标，再对候选集做第二次排序。

这是 2026 年大数据挑战赛的开发代码。我参与方案设计和实验比较，编码过程中使用了 AI 辅助，团队提交由队友继续调参。这里以最后保留的 `New - 副本` 为默认版本。

**[最终模型](code/src/model.py) · [训练目标](code/src/train.py) · [二阶段排序](code/src/improved_pipeline.py) · [所有版本原文件对照](VERSIONS.md)**

## 最终版怎么选股

| 步骤 | 主要实现 | 值得查看的地方 |
|---|---|---|
| 整理输入 | [数据读取](code/src/data_provider.py) · [日期切分](code/src/split_train_test.py) · [标准化](code/src/feature_scaler.py) | 同一天的股票怎样对齐，跨截面特征怎样缩放 |
| 序列建模 | [model.py](code/src/model.py) · [train.py](code/src/train.py) | 60 日窗口、特征注意力、跨股票注意力与多任务损失 |
| 第一阶段打分 | [predict.py](code/src/predict.py) | 合并排序、收益和头部分类得分 |
| 二阶段排序 | [improved_pipeline.py](code/src/improved_pipeline.py) · [config.py](code/src/config.py) | 用 T+1 到 T+5 开盘价计算标签，默认筛出 150 个候选，以 XGBoost 重新排序并分配权重 |

按日期滚动验证时，还需要追踪第一阶段的分数由哪一段训练数据产生。即使二阶段设置了时间间隔，如果模型看过待验证周，再用它回填该周的历史得分，仍会高估泛化能力。

## 各次迭代

| 目录 | 研究内容 |
|---|---|
| [baseline](code/src/baseline) | 赛方 THU-BDC2026-main 的 Transformer 原始实现，作为比较起点 |
| [gru](code/src/gru) · [gru_lstm_patchtst](code/src/gru_lstm_patchtst) | ImprovedStockGRU、StockPatchTST 和 LSTM 的早期实验 |
| [gru_xgboost](code/src/gru_xgboost) · [修订版](code/src/gru_xgboost_revised) | GRU 与树模型组合的两套训练和预测流程 |
| [gru_xgboost_rank](code/src/gru_xgboost_rank) | 常规训练与排序训练并存，可比较 [train.py](code/src/gru_xgboost_rank/train.py) 和 [train_rank.py](code/src/gru_xgboost_rank/train_rank.py) |
| [gru_xgboost_device](code/src/gru_xgboost_device) | 另一版特征处理、设备选择和训练切分 |
| [lstm_xgboost](code/src/lstm_xgboost) | LSTM 与 XGBoost 流程，训练入口为 [train_lstm_pipeline.py](code/src/lstm_xgboost/train_lstm_pipeline.py) |
| [chronos](code/src/chronos) | 用 Amazon Chronos 预训练模型做多步推理。预测逻辑在 [train.py](code/src/chronos/train.py) 中 |
| [transformer_code2](code/src/transformer_code2) | 三个后期目录中相同的 `code2/src` 分支，保留独立的模型训练与二阶段入口 |
| [transformer_tuning](code/src/transformer_tuning) | `New` 版，保留事件特征、两套调参入口，默认 200 个候选、10 折 |
| [transformer_master](code/src/transformer_master/config.py) | 旧仓库快照，与最终版共用模型、训练和预测文件，配置不同 |
| [code/src](code/src) | `New - 副本` 最终开发版，默认 150 个候选、8 折。保留比赛启动脚本使用的直接路径 |

## 按原工程阅读和运行

根目录延续比赛框架。下载、清洗、日期切分和多模型共用模块集中在 `code/src/`，同名但内容不同的数据脚本用后缀区分。[对照表](VERSIONS.md) 给出每个版本的文件位置和复原方法。

- **环境**　[pyproject.toml](pyproject.toml) 指定 Python 3.10 至 3.12。原依赖清单没有列全各分支的包。默认树模型另需 XGBoost，Chronos 分支另需 chronos-forecasting。最终版 Transformer 按 CUDA 环境配置。
- **输入**　自行准备有权使用的 [日线数据](data/README.md)。已有 `data/train.csv` 时，从仓库根目录按下列顺序调用原入口。最后一条会更新 `output/result.csv`，需比较两次预测时请分别保存结果。
- **历史版本**　建议将某一版本按对照表恢复到独立目录，各自使用单独的 `model/`、`temp/` 和 `output/`。这样原脚本里的同名模块与相对路径仍指向当时的实现。

```bash
python code/src/train.py
python code/src/predict.py
python code/src/improved_pipeline.py
```

**原版入口的已知行为**　[train.sh](train.sh) 直接进入二阶段。默认配置会寻找第一阶段权重。[test.sh](test.sh) 传入预测参数，但最终版 `parse_args()` 只从默认值和配置构建参数，不解析这两个命令行开关。请勿把它当作只读预测命令。回测脚本可能改写配置，原比赛评测工具会清理临时目录，运行前请使用独立工作副本。

## 实验记录与来源

[九份原始选模记录](validation/README.md) 来自 `New` 中的多窗口实验，包含 20、40、60 日窗口和三个种子。这些数值只是各轮选模记录，不能用于推断本仓库默认版本的实际收益。

赛方原始代码见 [baseline](code/src/baseline) 和 [test](test)，后者是比赛评测工具。模型和数据处理逻辑保留各版原文。部分下载脚本已去除凭据，回测脚本中的机器路径已相对化。仓库不提供行情、账户、模型权重或竞赛提交包。上游框架、预训练模型及比赛材料按各自条款使用。本次归档仅做源码比对与静态核查。
