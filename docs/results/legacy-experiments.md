# Improved Experiments

## Baseline Snapshot

- Original project: Transformer cross-sectional ranker, 60-day sequence, 158+39 TA/alpha features.
- Label target: T+1 open to T+5 open return.
- Submission logic: Stage1 candidate filtering, configurable lean second-stage trees, optional per-stock tree override, dynamic risk-aware weighting.

## Selected Walk-Forward Experiment

- Selection metric: robust_score
- Experiment: rank_gate+risk_adjusted_top5
- Stage1/candidate pool: transformer top150
- Mean portfolio return: 0.01784626
- Return std / worst window / win rate: 0.04380069 / -0.04559189 / 0.6250
- Mean final_score-style metric: 0.09796736
- Top1/Top3/Top5 hit: 0.0750 / 0.0333 / 0.0500
- Selection score: -0.01317247

## Top Experiments By Selection Metric

| experiment_name                       |   portfolio_return |   final_score |   selection_score |   robust_score |   worst_window_score |   win_rate |   top5_hit |   worst_max_drawdown |
|:--------------------------------------|-------------------:|--------------:|------------------:|---------------:|---------------------:|-----------:|-----------:|---------------------:|
| rank_gate+risk_adjusted_top5          |          0.0178463 |     0.0979674 |        -0.0131725 |     -0.0233668 |           -0.0455919 |      0.625 |      0.05  |            -0.190359 |
| stage1_rank_gate+risk_adjusted_top5   |          0.0187541 |     0.101796  |        -0.0134213 |     -0.0241416 |           -0.0487586 |      0.625 |      0.055 |            -0.20987  |
| rank_gate+linear_positive_top5        |          0.0165828 |     0.0910516 |        -0.0143776 |     -0.0251894 |           -0.0463839 |      0.5   |      0.05  |            -0.21201  |
| stage1_rank_gate+linear_positive_top5 |          0.0172737 |     0.0936581 |        -0.0147494 |     -0.0254312 |           -0.0498803 |      0.625 |      0.055 |            -0.233788 |
| rank_pos_return+risk_adjusted_top5    |          0.016769  |     0.0883949 |        -0.0158395 |     -0.0266577 |           -0.0449888 |      0.625 |      0.07  |            -0.246482 |
| rank_only+risk_adjusted_top5          |          0.0152396 |     0.0849936 |        -0.0164015 |     -0.026938  |           -0.050253  |      0.625 |      0.045 |            -0.214134 |
| precision_gate_only+softmax_top5      |          0.0252209 |     0.131395  |        -0.0139164 |     -0.0277057 |           -0.0629732 |      0.625 |      0.065 |            -0.244728 |
| rank_gate+softmax_top5                |          0.015133  |     0.0979346 |        -0.0177339 |     -0.0287687 |           -0.0506522 |      0.625 |      0.05  |            -0.268615 |
| rank_only+linear_positive_top5        |          0.0137307 |     0.0771314 |        -0.0179653 |     -0.0291727 |           -0.051452  |      0.5   |      0.045 |            -0.238636 |
| rank_pos_return+linear_positive_top5  |          0.0158399 |     0.082482  |        -0.0181638 |     -0.0296674 |           -0.0513527 |      0.625 |      0.07  |            -0.265823 |

## Final Result

- Result path: output/result.csv

|   stock_id |      weight |
|-----------:|------------:|
|     688256 | 0.447204    |
|     688008 | 0.402252    |
|     688303 | 0.135274    |
|     300782 | 0.0149681   |
|     002916 | 0.000301104 |

## Tushare Switch

Set `config['improved_pipeline']['provider'] = 'tushare'` and configure `TUSHARE_TOKEN` in the environment. Without a token or the tushare package, the provider uses local CSV snapshots.

## Notes

- News/sentiment features are optional. If `data/news_features.csv` is absent, zero lagged placeholders are used.
- `data/blacklist.csv` is optional. Soft penalties adjust scores; hard/exclude modes remove stocks.
- Backend, Stage1 source, candidate pool, portfolio methods, and feature mode are fixed in `code/src/config.py`.
- Current second-stage feature mode: `lean_stage1_raw`.
- Current pipeline softmax portfolio temperature: `0.03`.