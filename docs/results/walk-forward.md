# 滚动验证记录

[返回项目首页](../../README.md) · [New 历史本地得分与指标口径](new-results.md) · [时间切分与泄漏风险](../method.md#时间切分与泄漏风险) · [九次回看窗口选模](../../validation/README.md) · [逐配置明细](weekly-ranks.tsv) · [制图脚本](plot_hs300_ranks.py)

本页收录 Stage2 的滚动验证证据，与运行产物分开保存。各组证据互相独立：回看窗口选模见 [validation](../../validation/README.md)，历史十组的收益与综合分比较见 [独立结果页](legacy-tradeoff.md)。这里记录后续 Stage2 混合策略的收益与下行风险，以及同一批调参配置在连续两周的排名变化。原始自动报告见 [experiments_rank_attention.md](experiments_rank_attention.md) 与 [experiments_tune_stage2.md](experiments_tune_stage2.md)。

## 一、Stage2 混合策略：排序与门控头未超过纯回归头

![Stage2 十折滚动验证的平均窗口收益。被选中的回归头为 2.57%，排序/门控头均未超过纯回归头。](../figures/rank-attention.png)

最终 Stage2 用 XGBoost 训练四个输出头（排序、回撤门、位置、回归），十折 walk-forward 按 `portfolio_return` 选型。结果被选中的是**纯回归头** `regression_only+softmax_top5`，平均窗口收益 2.57%；排序头与回撤门控头没有超过它。

| 配置 | 平均窗口收益 | 最差窗口收益 | 正收益窗口占比 | 最差窗口内最大回撤 |
|---|---:|---:|---:|---:|
| **regression_only**+softmax_top5（选中） | **2.57%** | −7.73% | 70% | −34.87% |
| precision_gate_only+softmax_top5 | 1.31% | −6.17% | 60% | −28.14% |
| stage1_pos_gate+softmax_top5 | 0.70% | −7.02% | 60% | −31.11% |
| gate_pos+softmax_top5 | 0.56% | −7.06% | 60% | −31.62% |
| stage1_rank_gate+softmax_top5 | 0.56% | −10.09% | 60% | −40.31% |
| rank_gate+softmax_top5 | 0.50% | −10.14% | 60% | −40.96% |
| rank_pos_return+softmax_top5 | 0.41% | −11.26% | 60% | −43.38% |
| stage2_balanced+softmax_top5 | 0.40% | −10.71% | 60% | −42.68% |
| positive_only+softmax_top5 | 0.40% | −10.06% | 60% | −39.42% |
| stage1_stacked_balanced+softmax_top5 | 0.38% | −10.50% | 60% | −41.38% |
| blend_equal+softmax_top5 | 0.31% | −10.08% | 60% | −41.61% |
| rank_only+softmax_top5 | 0.26% | −11.25% | 60% | −43.07% |

这组实验用 Transformer 候选池 `candidate_size=200`、57 个二阶段特征（`lean_stage1_raw`），十折、`fold_step=15` 把验证周分散到不同行情区间。收益与回撤按比例乘 100 显示。上游权重缺少逐折训练截止日期，无法确认所有打分均为折外预测，因此这些数字用于方案选择对照，不是样本外收益承诺。排序头与回撤门控头没有带来验证收益提升，是这轮实验的直接结论。

另一组独立的 [tune_stage2 调参实验](experiments_tune_stage2.md) 搜索组合温度等超参，报告列出的组合平均窗口收益为负，同样作为未起作用的探索保留。

## 二、跨周排名：首周领先组次周降至并列第 50

![两周均有效的 63 组配置中，A 组从并列第 1 变为并列第 50，B 组从并列第 32 变为并列第 1。](../figures/hs300-ranks.png)

把 2026 年 6 月 8–12 日与 6 月 15–19 日两次调参记录按四项参数配对。每周 90 组配置，63 组两周都成功打分，27 组失败。按各周原始得分降序排名，同分并列，名次等于 1 加本周得分严格更高的有效配置数。

| 组别 | 记录编号 | 候选上限 | 特征模式 | 融合策略 | 首周本地分 | 次周本地分 | 名次变化 |
|---|---|---:|---|---:|---:|---:|---|
| A | P3-16 至 P3-18 | 200 | engineered_plus_stage1 | return_focused | 0.060956 | 0.108047 | 并列第 1 → 并列第 50 |
| B | P1-1 至 P1-3 | 150 | lean_stage1_raw | default | 0.020311 | 0.162801 | 并列第 32 → 并列第 1 |

A 组次周的绝对得分更高，名次却下降，原因是有 49 组配置在次周得分更高。图中比较的是每周内部的相对名次。两条高亮线各含 0.03、0.05、0.08 三种温度，且两组还同时改变了特征模式与融合策略，不能把名次变化单独归因于候选上限或温度。首周 P3-3 日志标注了权重归一化后重新评分，[逐配置明细](weekly-ranks.tsv)保留该标记。

63 组配置形成 36 条不同的排名轨迹，同轨迹的线会重合。失败的 27 组均为二阶段的 `stage1_only` 特征模式，得分与名次留空，未记为零。`failure_reason` 记录特征构造阶段的截断调用栈；日志未留下完整异常类型，不推断根因。这里只使用已有的调参记录，没有重新训练或跑完整回测，也不能据此推断长期实盘表现。

### 复算与离线重画

仅复算排名和制图不需要行情、权重或 GPU。在仓库根目录运行：

```bash
python -m pip install matplotlib
python docs/results/plot_hs300_ranks.py docs/results/weekly-ranks.tsv --out docs/figures/hs300-ranks.png
python docs/results/plot_rank_attention.py --out docs/figures/rank-attention.png
```

[制图脚本](plot_hs300_ranks.py)用原始得分重算排名，并与表中存档排名比对；[逐配置明细](weekly-ranks.tsv)已脱敏，不含本机路径、报错堆栈和 CSV 股票明细，支持离线重画。

## 三、来源与迁移

本页数据来自最终项目目录 已提供的本地开发快照（基于 `ec774bd931ad9e864a81385cefe91ca1ebfbc37d`，含后续未提交改动）：

- Stage2 十折结果：`logs/improved_rank_attention/experiment_summary.csv`，字段完整精度存于 [stage2-summary.tsv](stage2-summary.tsv)，对应自动报告 [experiments_rank_attention.md](experiments_rank_attention.md)。
- tune_stage2 结果：`experiments_tune_stage2.md`。
- 跨周排名：`回测记录_8_12.txt`、`回测记录_15_19.txt`，与工程仓 [Quantitative-Stock-Forecasting-hs300](https://github.com/MISAKI2636/Quantitative-Stock-Forecasting-hs300) 提交 `49acfd52792f4465827d1ef3f68b5dbeb72aea4a` 内容一致（脱敏后为 [weekly-ranks.tsv](weekly-ranks.tsv)）。

迁移与验证方法见仓库根目录的 [MIGRATION.md](../../MIGRATION.md)。
