# 沪深 300 周度排序｜用 Transformer 与 XGBoost 从同日股票中选出至多五只

> 我设计并比较序列建模与截面排序方案，用 Codex 辅助编码。历史实验中，20 日窗口的平均验证分最高。团队最终使用队友调参的版本提交，未获奖。

## 结果速览

| 读者关心的问题 | 可核实的结论 |
|---|---|
| 默认代码做了什么 | [个人最终开发版](code/src/config.py) 用 60 日序列打分，二阶段默认采用 XGBoost、150 只候选上限、8 折滚动验证 |
| 历史实验得分如何 | [九份选模记录](validation/README.md) 中，20、40、60 日窗口的平均最佳验证分依次为 **0.029477、0.024462、0.014639** |
| 20 日是否始终领先 | 三个种子中领先两次。种子 2024 下，[40 日](validation/records/window_40/seed_2024/final_score.txt) 得 0.028165，[20 日](validation/records/window_20/seed_2024/final_score.txt) 得 0.018278 |
| 最终提交得分是多少 | 仓库未附可核验的团队提交分数。历史选模分不能代表默认开发版收益或比赛排名 |

[窗口与种子验证研究](validation/README.md) · [版本对照](VERSIONS.md) · [面试问答](docs/INTERVIEW.md)

## 方法

```mermaid
flowchart TD
  A[按日期对齐日线] --> B[Transformer 序列与截面建模]
  B --> C[第一阶段分数与衍生特征]
  C --> D[XGBoost 打分与融合]
  C --> E[按日限制候选范围]
  D --> E
  E --> F[候选内排序与权重分配]
```

1. [切分日期](code/src/scripts/split_train_test.py)，按[数据接口](code/src/data_provider.py)对齐股票，检查[特征缩放](code/src/feature_scaler.py)的拟合范围。
2. [Transformer](code/src/model.py) 同时处理时间序列、特征权重和跨股票关系。[训练目标](code/src/train.py)联合考虑相对排名、收益与头部分类。
3. [第一阶段推理](code/src/predict.py)融合三类信号。[默认配置](code/src/config.py)对排序、收益和头部分类分别赋权 0.60、0.25、0.15。
4. [二阶段流程](code/src/improved_pipeline.py)以 T+1 到 T+5 的开盘价变化构造标签，按日转为截面分位排名。先对样本打分和融合，再用第一阶段排名限制候选范围，最后分配权重。
5. 同一文件的 `run_walk_forward` 按时间评估候选组合。默认验证窗和隔离带各 5 个交易日。第一阶段分数的生成时间仍需单独核查。

## 快速开始

在仓库根目录运行下面的 Python 3.10+ 示例，仅用标准库复算三个均值。无需行情、GPU 或网络。

```python
from pathlib import Path
from statistics import mean

for window in (20, 40, 60):
    scores = []
    for seed in (42, 2024, 3407):
        path = Path(f"validation/records/window_{window}/seed_{seed}/final_score.txt")
        record = path.read_text(encoding="utf-8").replace("\\n", "\n")
        assert "Selection metric: submission_score" in record
        scores.append(float(record.split("Best score:")[-1].strip()))
    print(window, f"{mean(scores):.6f}")
```

输出应与上表一致。示例只复核已保存的分数。

<details>
<summary>完整训练所需条件与运行顺序</summary>

按 [Python 环境](pyproject.toml)准备 3.10–3.12、CUDA、兼容的 PyTorch 与 XGBoost。各历史分支依赖不同，Chronos 另需 chronos-forecasting。按[行情说明](data/README.md)准备有权使用的 `data/train.csv`。以下命令在独立副本中执行，最后两步可能写入同一个 `output/result.csv`。

```bash
python code/src/train.py
python code/src/predict.py
python code/src/improved_pipeline.py
```

[train.sh](train.sh) 直接进入二阶段，需要第一阶段权重。[test.sh](test.sh) 传参未被默认版 `parse_args` 解析，运行时可能触发训练。回测脚本可能改写配置，赛方评测工具可能清理临时目录。

</details>

## 目录导航

| 版本 | 入口与范围 |
|---|---|
| **个人最终开发版** | [code/src 根层](code/src) 对应原工程 `New - 副本`。从 [config.py](code/src/config.py) 和 [improved_pipeline.py](code/src/improved_pipeline.py) 开始 |
| 历史选模 | [transformer_tuning](code/src/transformer_tuning) 对应 `New`，保存[九份验证记录](validation/README.md)。另有 [code2](code/src/transformer_code2) 和[旧配置](code/src/transformer_master/config.py) |
| 早期序列模型 | [GRU](code/src/gru) · [GRU、LSTM 与 PatchTST](code/src/gru_lstm_patchtst) · [Chronos](code/src/chronos/train.py) |
| 序列与树模型组合 | [GRU 初版](code/src/gru_xgboost) · [修订版](code/src/gru_xgboost_revised) · [排序损失](code/src/gru_xgboost_rank/train_rank.py) · [设备分支](code/src/gru_xgboost_device) · [LSTM 分支](code/src/lstm_xgboost/train_lstm_pipeline.py) |
| 赛方原版 | [Transformer 基线](code/src/baseline) · [评测工具](test) |

各版共用文件和恢复步骤见 [VERSIONS.md](VERSIONS.md)。请将不同版本的模型、临时文件和输出分开存放。

## 我的贡献与收获

这是 2026 年大数据挑战赛团队项目。我参考赛方基线和已有树模型思路，独立尝试 XGBoost、GRU、分组分类、改进 Transformer 与二阶段排序。主要编码由 Codex 辅助完成。队友负责最终提交所用的调参，仓库未提供可逐项核对的团队参数差异。

我在复核时把选模记录与预测链分开检查。二阶段按时间切分，只能约束这一层的训练样本。上游分数仍需追溯到产生它的模型和训练截止日。

## 局限与下一步

- 历史记录按各自最佳 epoch 取分，且收益裁剪边界随窗口变化。现有材料无法分离窗口和预处理的影响。
- 先按周生成折外预测，逐行记录模型训练截止日、标签结束日和打分日。再比较第一阶段与二阶段在同一留出周的配对分差。
- 预留连续时间段做一次最终评估，冻结候选规模、融合权重和选择规则。

## 来源与使用范围

基线来自 THU-BDC2026-main。Chronos 分支使用 Amazon Chronos。按赛事和各上游项目条款使用。仓库不提供行情、账户、权重或团队提交包。展示范围限实验设计与历史选模记录。
