# Improved Experiments

## Baseline Snapshot

- Original project: Transformer cross-sectional ranker, 60-day sequence, 158+39 TA/alpha features.
- Label target: T+1 open to T+5 open return.
- New structure: lightweight regime-gated factor attention plus pairwise rank and drawdown-risk heads.

## Selected Walk-Forward Experiment

- Selection metric: robust_score
- Experiment: rank_only+softmax_top5_T0.020
- Stage1/candidate pool: unknown, no hard filter
- Mean portfolio return: -0.00493670
- Return std / worst window / win rate: 0.05027297 / -0.14581069 / 0.4000
- Mean final_score-style metric: 0.00515152
- Top1/Top3/Top5 hit: 0.0400 / 0.0667 / 0.0880
- Selection score: 0.82000000

## Top Experiments By Selection Metric

| experiment_name                           |   portfolio_return |   final_score |   selection_score |   robust_score |   worst_window_score |   win_rate |   top5_hit |   worst_max_drawdown |
|:------------------------------------------|-------------------:|--------------:|------------------:|---------------:|---------------------:|-----------:|-----------:|---------------------:|
| rank_only+softmax_top5_T0.020             |        -0.0049367  |   0.00515152  |          0.82     |       0.82     |            -0.145811 |        0.4 |      0.088 |            -0.233982 |
| rank_only+softmax_top5_T0.050             |        -0.00604225 |   0.000440902 |          0.721891 |       0.721891 |            -0.186347 |        0.4 |      0.088 |            -0.233893 |
| rank_gate+softmax_top5_T0.050             |        -0.00854901 |  -0.00351971  |          0.549957 |       0.549957 |            -0.237072 |        0.4 |      0.088 |            -0.237699 |
| rank_gate+softmax_top5_T0.020             |        -0.00883526 |   0.000837873 |          0.482405 |       0.482405 |            -0.28193  |        0.4 |      0.088 |            -0.262818 |
| rank_only+capped_softmax_top5_T0.020      |        -0.0100131  |  -0.0754583   |          0.328727 |       0.328727 |            -0.316276 |        0.2 |      0.088 |            -0.204322 |
| rank_only+rank_score_weighted_top5_T0.050 |        -0.0113407  |  -0.0887506   |          0.225051 |       0.225051 |            -0.353427 |        0.2 |      0.088 |            -0.208435 |
| rank_only+rank_score_weighted_top5_T0.020 |        -0.0113407  |  -0.0887506   |          0.225051 |       0.225051 |            -0.353427 |        0.2 |      0.088 |            -0.208435 |
| rank_gate+capped_softmax_top5_T0.020      |        -0.0113917  |  -0.0870945   |          0.200762 |       0.200762 |            -0.371408 |        0.2 |      0.088 |            -0.197065 |
| rank_only+capped_softmax_top5_T0.050      |        -0.0126718  |  -0.0995713   |          0.173643 |       0.173643 |            -0.347839 |        0.2 |      0.088 |            -0.227207 |
| rank_gate+rank_score_weighted_top5_T0.020 |        -0.0125224  |  -0.0965321   |          0.159302 |       0.159302 |            -0.364863 |        0.2 |      0.088 |            -0.215336 |

## Final Result

- Result path: output/result.csv

|   stock_id |   weight |
|-----------:|---------:|
|     300408 |  1       |
|     603799 |  2.1e-09 |
|     000977 |  2.1e-09 |
|     002353 |  2.1e-09 |
|     002938 |  1.9e-09 |

## Tushare Switch

Set `config['improved_pipeline']['provider'] = 'tushare'` and configure `TUSHARE_TOKEN` in the environment. Without a token or the tushare package, the provider uses local CSV snapshots.

## Notes

- News/sentiment features are optional. If `data/news_features.csv` is absent, zero lagged placeholders are used.
- `data/blacklist.csv` is optional. Soft penalties adjust scores; hard/exclude modes remove stocks.
- Backend, Stage1 source, candidate pool, portfolio methods, and feature mode are fixed in `code/src/config.py`.
- Current second-stage feature mode: `lean_stage1_raw`.
- Current pipeline softmax portfolio temperature: `0.02`.
- Current Stage2 model heads: `['gate', 'rank']`.
- All downloaded historical rows remain in train; supervised labels are naturally unavailable only for the latest five rows per stock.