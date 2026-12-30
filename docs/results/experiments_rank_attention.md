# Improved Experiments

## Baseline Snapshot

- Original project: Transformer cross-sectional ranker, 60-day sequence, 158+39 TA/alpha features.
- Label target: T+1 open to T+5 open return.
- New structure: lightweight regime-gated factor attention plus pairwise rank and drawdown-risk heads.

## Selected Walk-Forward Experiment

- Selection metric: portfolio_return
- Experiment: regression_only+softmax_top5
- Stage1/candidate pool: transformer, top200
- Mean portfolio return: 0.02568401
- Return std / worst window / win rate: 0.05928457 / -0.07730403 / 0.7000
- Mean final_score-style metric: 0.01729844
- Top1/Top3/Top5 hit: 0.1200 / 0.0800 / 0.0840
- Selection score: -0.01941908

## Top Experiments By Selection Metric

| experiment_name                      |   portfolio_return |   final_score |   selection_score |   robust_score |   worst_window_score |   win_rate |   top5_hit |   worst_max_drawdown |
|:-------------------------------------|-------------------:|--------------:|------------------:|---------------:|---------------------:|-----------:|-----------:|---------------------:|
| regression_only+softmax_top5         |         0.025684   |     0.0172984 |        -0.0194191 |     -0.0355064 |           -0.077304  |        0.7 |      0.084 |            -0.348653 |
| precision_gate_only+softmax_top5     |         0.0131491  |    -0.0487685 |        -0.0291517 |     -0.0443064 |           -0.0617187 |        0.6 |      0.06  |            -0.281367 |
| stage1_pos_gate+softmax_top5         |         0.00696954 |    -0.0849279 |        -0.0319995 |     -0.0459917 |           -0.0702272 |        0.6 |      0.052 |            -0.311144 |
| gate_pos+softmax_top5                |         0.0056426  |    -0.0939573 |        -0.032541  |     -0.0462266 |           -0.0706117 |        0.6 |      0.056 |            -0.316231 |
| stage1_rank_gate+softmax_top5        |         0.00560517 |    -0.115618  |        -0.0425364 |     -0.0608118 |           -0.100939  |        0.6 |      0.06  |            -0.40305  |
| rank_gate+softmax_top5               |         0.00496608 |    -0.120456  |        -0.0433821 |     -0.0617493 |           -0.101399  |        0.6 |      0.06  |            -0.40961  |
| rank_pos_return+softmax_top5         |         0.00406029 |    -0.12998   |        -0.0467707 |     -0.0663546 |           -0.112577  |        0.6 |      0.064 |            -0.433823 |
| stage2_balanced+softmax_top5         |         0.0039848  |    -0.128139  |        -0.0451168 |     -0.0639004 |           -0.107147  |        0.6 |      0.064 |            -0.426784 |
| positive_only+softmax_top5           |         0.00397169 |    -0.114368  |        -0.0421133 |     -0.0595603 |           -0.100647  |        0.6 |      0.056 |            -0.394181 |
| stage1_stacked_balanced+softmax_top5 |         0.00381427 |    -0.127468  |        -0.0450796 |     -0.0637362 |           -0.104954  |        0.6 |      0.06  |            -0.413788 |

## Final Result

- Result path: output/result.csv

|   stock_id |    weight |
|-----------:|----------:|
|     300418 | 0.36273   |
|     300394 | 0.330189  |
|     600460 | 0.220465  |
|     001280 | 0.0561038 |
|     600570 | 0.0305122 |

## Tushare Switch

Set `config['improved_pipeline']['provider'] = 'tushare'` and configure `TUSHARE_TOKEN` in the environment. Without a token or the tushare package, the provider uses local CSV snapshots.

## Notes

- News/sentiment features are optional. If `data/news_features.csv` is absent, zero lagged placeholders are used.
- `data/blacklist.csv` is optional. Soft penalties adjust scores; hard/exclude modes remove stocks.
- Backend, Stage1 source, candidate pool, portfolio methods, and feature mode are fixed in `code/src/config.py`.
- Current second-stage feature mode: `lean_stage1_raw`.
- Current pipeline softmax portfolio temperature: `auto`.
- Current Stage2 model heads: `['gate', 'pos', 'rank', 'reg']`.
- All downloaded historical rows remain in train; supervised labels are naturally unavailable only for the latest five rows per stock.