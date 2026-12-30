# 十组历史配置：平均收益与综合分

[项目首页](../../README.md) · [报告原文](legacy-experiments.md) · [十行数据](legacy-summary.tsv) · [制图与复算](plot_tradeoff.py)

![平均收益与最差窗口收益的十组散点，两个最优点采用不同颜色与形状。](../figures/validation-tradeoff.png)

在报告列出的十组中，`precision_gate_only+softmax_top5` 的平均窗口收益最高，为 2.52%，最差窗口收益 −6.30%；`rank_gate+risk_adjusted_top5` 的综合分 `robust_score` 最高，对应 1.78% 和 −4.56%。配置作为整体比较，不拼接不同配置的最佳数字。

数据来自工程仓提交 `49acfd52792f4465827d1ef3f68b5dbeb72aea4a` 的 `experiments.md`。候选上限为 150，历史报告按 `robust_score` 选型。`selection_score` 是另一列分数；`worst_window_score` 是最差窗口收益，`worst_max_drawdown` 才是报告中的最差窗口内最大回撤。所有收益字段乘 100 显示百分数，不做年化。

上游权重缺逐折训练截止日期，无法确认所有打分都是折外预测。这里只复算既有报告，不是独立留出测试或实盘收益。后续 [Stage2 十折报告](walk-forward.md) 使用另一套实验设置。

从仓库根目录执行 `python docs/results/plot_tradeoff.py`，会解析原报告全部十行、核验两种领先配置并生成 TSV 与散点图。依赖 Matplotlib 和中文字体，不依赖行情或旧仓。
