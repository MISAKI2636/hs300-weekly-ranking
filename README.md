# 沪深 300 周度选股与排序｜CSI 300 Weekly Stock Ranking

**2026 年大数据挑战赛 · 团队项目**　`Python` · `PyTorch` · `Transformer` · `XGBoost` · `Learning to Rank`

每周从沪深 300 股票池中选出最多 **5 只股票**并分配权重。默认方案用 **Transformer** 分析过去 60 个交易日的量价变化，再用 **XGBoost** 对候选股票进行二次排序。

**我的工作**　我参与方案设计和实验比较，重点考察了两种选股方法。第一种用 GRU 或 LSTM 提取个股时序特征，再交给树模型打分。第二种基于赛方 Transformer 直接学习股票间的相对次序，再对候选股重新排序。编码时使用了 AI 辅助，队友在提交比赛方案前继续调参。

*I helped design and compare models for weekly stock selection in the 2026 Big Data Challenge. The two-stage pipeline uses a Transformer to score CSI 300 stocks and XGBoost to refine the ranking before assigning portfolio weights.*

[模型实现](code/src/model.py) · [两阶段排序](code/src/improved_pipeline.py) · [实验记录](validation/README.md) · [版本对照](VERSIONS.md)

## 从 60 个交易日的行情到 5 只股票

对每个预测日 T，训练代码先计算每只股票从 T+1 开盘到 T+5 开盘的收益率，再对同一批股票排序。这样就能同时学习收益率的大小和股票之间的相对名次。

| 环节 | 默认实现 | 对应代码 |
|---|---|---|
| 量价特征 | 计算动量、波动率和成交量等特征，按交易日对股票做横截面标准化 | [特征构造](code/src/utils.py) · [标准化](code/src/feature_scaler.py) |
| 时序建模 | Transformer 读取 60 日序列，融合股票 ID 嵌入，通过跨股票注意力比较同日股票 | [模型](code/src/model.py) · [训练](code/src/train.py) |
| 多任务打分 | 同时学习相对排序、收益率和能否进入前 10 名。推理时将三路输出转成百分位排名，按 60%、25%、15% 加权 | [分数融合](code/src/predict.py) · [配置](code/src/config.py) |
| 二次排序 | XGBoost 按日期分组学习股票间的次序，同时估计收益、上涨概率和满足回撤等条件的概率。将第一阶段排名前 150 的股票按综合得分重新排序 | [二阶段模型](code/src/improved_pipeline.py#L561) · [候选筛选](code/src/improved_pipeline.py#L1021) |
| 组合输出 | 比较按波动率调整、线性和 Softmax 三种权重方案。输出股票代码和权重，检查股票数不超过 5、权重之和为 1 | [权重计算](code/src/improved_pipeline.py#L1490) · [输出校验](code/src/improved_pipeline.py#L1799) |

[赛方基线](code/src/baseline/model.py) 已包含时序编码和跨股票注意力。当前开发版增加了股票 ID 嵌入、收益率回归和前 10 名分类任务。第二阶段将第一阶段的分数及其衍生特征与原始行情一起输入树模型。

## 实验结果与局限｜Key Results

**回看更长的历史，验证分就更高吗？** 在早期版本的 9 次训练中，20 日配置在种子 42 和 3407 下得分最高，40 日配置在种子 2024 下得分最高。各组的收益裁剪设置也有差异，无法把分差单独归因于窗口长度。

| 历史窗口 | 种子 42 | 种子 2024 | 种子 3407 |
|---|---:|---:|---:|
| 20 日 | **0.040093** | 0.018278 | **0.030060** |
| 40 日 | 0.029815 | **0.028165** | 0.015407 |
| 60 日 | 0.027742 | 0.002765 | 0.013409 |

表中列出[早期调参版](code/src/transformer_tuning/train.py#L243)每次训练的最佳验证分 `submission_score`。计算时，先取模型排名前 5 的股票，再对它们的收益率标签求平均，详见[九份原始记录](validation/README.md)。**这些是选模记录，不代表实际收益，也不能作为当前两阶段模型的样本外表现。**

当前版本的[二阶段滚动验证](code/src/improved_pipeline.py#L1623)默认最多划分 8 折，每折验证 5 个交易日，训练与验证之间留出 5 个交易日，比较 12 种评分方案与 3 种权重方法。

**仍需排除的风险**　默认流程用同一份 Transformer 权重回算历史分数。如果模型训练时已见过验证周的数据，二阶段的时间间隔也无法消除信息泄漏。严格评估时应逐期用当时可用的数据训练第一阶段，把独立生成的历史分数通过 `stage1_score_path` 传入。

## 运行与复核

仓库保留比赛开发代码，未附行情、模型权重和最终提交包。默认版本位于 [`code/src/`](code/src)，其他实验分支及共用文件见 [VERSIONS.md](VERSIONS.md)。

1. 按 [pyproject.toml](pyproject.toml) 准备 Python 3.10–3.12 和项目依赖，另安装 `xgboost`。默认训练配置需要支持 CUDA 的 NVIDIA GPU。
2. 按[行情字段说明](data/README.md)准备有权使用的 `data/train.csv`，保留股票代码的前导零。
3. 从仓库根目录依次运行以下命令。第一步训练 Transformer，第二步读取模型权重，执行滚动验证、训练树模型并生成组合。

```bash
python code/src/train.py
python code/src/improved_pipeline.py
```

| 输出 | 内容 |
|---|---|
| `output/result.csv` | 最新交易日对应的组合，字段为 `stock_id`、`weight` |
| `logs/latest_scores.csv` | 最新交易日的候选股票及评分 |
| `logs/experiment_log.csv`、`logs/experiment_summary.csv` | 各折验证明细与评分、权重方案对比 |

单独运行 [predict.py](code/src/predict.py) 可查看第一阶段的选股结果，它会写入同一个 `output/result.csv`。比较两阶段结果前请先另存文件。

<details>
<summary>其他实验与原始脚本注意事项</summary>

- **时序模型实验**　[GRU + XGBoost](code/src/gru_xgboost) · [GRU 排序训练](code/src/gru_xgboost_rank) · [LSTM + XGBoost](code/src/lstm_xgboost) · [Chronos](code/src/chronos)
- **比赛入口**　[train.sh](train.sh) 直接调用二阶段。当前 [parse_args()](code/src/improved_pipeline.py#L1998) 从配置读取参数，未解析 [test.sh](test.sh) 传入的命令行开关。仅做推理时，需先备齐模型产物并在 [config.py](code/src/config.py) 的 `improved_pipeline` 中设置 `predict_only=True`。
- **历史版本**　不同版本有同名模块。请按[文件对照表](VERSIONS.md)在独立副本中恢复对应目录。回测脚本可能改写配置，[赛方评测工具](test)会清理临时目录。上游框架、预训练模型及比赛材料按各自条款使用。

</details>
