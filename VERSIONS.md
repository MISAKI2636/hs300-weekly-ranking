# 版本与原文件对照

第一列是原工程路径，第二列链接到归并后的文件。同一链接可被多个版本共用。统一换行后相同的文件只存一份。临时配置修改脚本、本地批处理、自动备份及执行产物未纳入。

最终版 `code/src/` 反映本地最终项目目录 已提供的本地开发快照（含未提交改动）的最新状态：Stage1 Transformer 候选池 `candidate_size=200`，Stage2 为四头 XGBoost（排序、回撤门、位置、回归）与市场状态门控因子注意力，十折 walk-forward 按 `portfolio_return` 选型。

## 跨版本共用的模块

| 原实验 | 还原到该版 `code/src/` 的文件 |
|---|---|
| GRU 升维副本 | [model.py](code/src/gru_xgboost_revised/model.py) 与修订版相同。只用当前目录的配置、特征和训练文件 |
| GRU 排序、LSTM + XGBoost | 共用 [set_seed.py](code/src/set_seed.py)，两版的 `config_rank.py` 各自保留 |
| New 调参版 | [utils.py](code/src/utils.py)、[data_provider.py](code/src/data_provider.py)、[device_utils.py](code/src/device_utils.py) 和 [feature_scaler.py](code/src/feature_scaler.py) 与最终版相同 |
| code2 | 在自己的 `code2/src/` 下使用上面四份文件以及 [历史 model.py](code/src/transformer_master/model.py)，另配本分支的配置、训练、预测和排序脚本 |

[外部历史回测](historical_backtest_external.py) 已改为调用 `code/src/scripts/split_train_test.py`，无需恢复旧目录。[逐段回测](run_backtest.py) 会写入配置和预测结果，使用原比赛的 [score_self.py](test/score_self.py) 计分。各版本中相同的官方评测工具统一存放在根目录的 [test](test)。

## 版本还原与入口

- [最终版](#final) 的模型入口仍在 `code/src`。先读配置和训练，再看预测与二阶段。
- 对照早期版本时，在独立目录中按左列还原文件名和相对路径。工程中多处使用 `from model import ...`，直接混用不同版本的同名模块会选错模型。
- `New`、`New - 副本` 和旧仓库快照共用同一套 [code2](#code2) 文件。旧仓快照与主仓基线的四份核心文件仅换行不同；当前默认入口已包含后续模型改动，历史代码应从来源提交还原，不能混用当前模型。
- 早期 `train-Lstm.py` 使用 `from model import StockLSTM`，需配套查看 `model-Lstm.py`。Chronos 的 `predict.py` 沿用官方脚本，实际 Chronos 推理写在 `train.py`。原来没有独立入口的版本未补写新入口。

[New - 副本](#final) · [New](#version-9) · [Quantitative-Stock-Forecasting-hs300-master](#version-11) · [后期三个目录共用的 code2](#code2) · [THU-BDC2026-main](#version-12) · [Chronos](#version-0) · [GRU网络](#version-7) · [GRU+Lstm代码副本](#version-2) · [GRU+XGBoost](#version-3) · [GRU+XGBoost - Claude修改](#version-4) · [GRU+Xgboost(升维）](#version-5) · [GRU+Xgboost(升维） - 副本](#version-6) · [Lstm+Xgboost](#version-8) · [官方目录中的同名嵌套副本](#version-14)

<a id="final"></a>

## New - 副本

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/config.py](code/src/config.py) |
| `code/src/data_provider.py` | [code/src/data_provider.py](code/src/data_provider.py) |
| `code/src/device_utils.py` | [code/src/device_utils.py](code/src/device_utils.py) |
| `code/src/feature_scaler.py` | [code/src/feature_scaler.py](code/src/feature_scaler.py) |
| `code/src/improved_pipeline.py` | [code/src/improved_pipeline.py](code/src/improved_pipeline.py) |
| `code/src/model.py` | [code/src/model.py](code/src/model.py) |
| `code/src/predict.py` | [code/src/predict.py](code/src/predict.py) |
| `code/src/train.py` | [code/src/train.py](code/src/train.py) |
| `code/src/utils.py` | [code/src/utils.py](code/src/utils.py) |
| `code/src/event_overlay_model.py` | [code/src/event_overlay_model.py](code/src/event_overlay_model.py) |
| `code/src/tune_stage2.py` | [code/src/tune_stage2.py](code/src/tune_stage2.py) |
| `code/src/tune_stage2_conservative.py` | [code/src/tune_stage2_conservative.py](code/src/tune_stage2_conservative.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test.py](code/src/scripts/split_train_test.py) |
| `get_stock_data_tushare.py` | [code/src/scripts/get_stock_data_tushare.py](code/src/scripts/get_stock_data_tushare.py) · 改用同项目的环境变量原行 |
| `historical_backtest_external.py` | [historical_backtest_external.py](historical_backtest_external.py) · 本地盘符改为相对目录 |
| `run_backtest.py` | [run_backtest.py](run_backtest.py) · 本地盘符改为相对目录 |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `docker-compose.yml` | [docker-compose.yml](docker-compose.yml) |
| `pyproject.toml` | [pyproject.toml](pyproject.toml) |
| `test.sh` | [test.sh](test.sh) |
| `train.sh` | [train.sh](train.sh) |
| `uv.lock` | [uv.lock](uv.lock) |

<a id="version-9"></a>

## New

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/transformer_tuning/config.py](code/src/transformer_tuning/config.py) |
| `code/src/data_provider.py` | [code/src/data_provider.py](code/src/data_provider.py) |
| `code/src/device_utils.py` | [code/src/device_utils.py](code/src/device_utils.py) |
| `code/src/event_overlay_model.py` | [code/src/transformer_tuning/event_overlay_model.py](code/src/transformer_tuning/event_overlay_model.py) |
| `code/src/feature_scaler.py` | [code/src/feature_scaler.py](code/src/feature_scaler.py) |
| `code/src/improved_pipeline.py` | [code/src/transformer_tuning/improved_pipeline.py](code/src/transformer_tuning/improved_pipeline.py) |
| `code/src/model.py` | [code/src/transformer_tuning/model.py](code/src/transformer_tuning/model.py) |
| `code/src/predict.py` | [code/src/transformer_tuning/predict.py](code/src/transformer_tuning/predict.py) |
| `code/src/train.py` | [code/src/transformer_tuning/train.py](code/src/transformer_tuning/train.py) |
| `code/src/tune_stage2.py` | [code/src/transformer_tuning/tune_stage2.py](code/src/transformer_tuning/tune_stage2.py) |
| `code/src/tune_stage2_conservative.py` | [code/src/transformer_tuning/tune_stage2_conservative.py](code/src/transformer_tuning/tune_stage2_conservative.py) |
| `code/src/utils.py` | [code/src/utils.py](code/src/utils.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_transformer_tuning.py](code/src/scripts/split_train_test_transformer_tuning.py) |
| `get_stock_data_tushare.py` | [code/src/scripts/get_stock_data_tushare_transformer_tuning.py](code/src/scripts/get_stock_data_tushare_transformer_tuning.py) · 改用同项目的环境变量原行 |
| `historical_backtest_external.py` | [historical_backtest_external.py](historical_backtest_external.py) · 本地盘符改为相对目录 |
| `run_backtest.py` | [run_backtest.py](run_backtest.py) · 本地盘符改为相对目录 |
| `run_backtest_15_19.py` | [run_backtest_15_19.py](run_backtest_15_19.py) · 本地盘符改为相对目录 |
| `run_backtest_8_12.py` | [run_backtest_8_12.py](run_backtest_8_12.py) · 本地盘符改为相对目录 |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `docker-compose.yml` | [docker-compose.yml](docker-compose.yml) |
| `pyproject.toml` | [pyproject.toml](pyproject.toml) |
| `test.sh` | [test.sh](test.sh) |
| `train.sh` | [train.sh](train.sh) |
| `uv.lock` | [uv.lock](uv.lock) |

<a id="version-11"></a>

## Quantitative-Stock-Forecasting-hs300-master

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/transformer_master/config.py](code/src/transformer_master/config.py) |
| `code/src/data_provider.py` | [code/src/data_provider.py](code/src/data_provider.py) |
| `code/src/device_utils.py` | [code/src/device_utils.py](code/src/device_utils.py) |
| `code/src/feature_scaler.py` | [code/src/feature_scaler.py](code/src/feature_scaler.py) |
| `code/src/improved_pipeline.py` | [code/src/improved_pipeline.py](code/src/transformer_master/improved_pipeline.py) |
| `code/src/model.py` | [code/src/model.py](code/src/transformer_master/model.py) |
| `code/src/predict.py` | [code/src/predict.py](code/src/transformer_master/predict.py) |
| `code/src/train.py` | [code/src/train.py](code/src/transformer_master/train.py) |
| `code/src/utils.py` | [code/src/utils.py](code/src/utils.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_transformer_master.py](code/src/scripts/split_train_test_transformer_master.py) |
| `get_stock_data_tushare.py` | [code/src/scripts/get_stock_data_tushare_transformer_master.py](code/src/scripts/get_stock_data_tushare_transformer_master.py) |
| `historical_backtest_external.py` | [historical_backtest_external.py](historical_backtest_external.py) · 本地盘符改为相对目录 |
| `run_backtest.py` | [run_backtest.py](run_backtest.py) · 本地盘符改为相对目录 |
| `run_backtest_15_19.py` | [run_backtest_15_19.py](run_backtest_15_19.py) · 本地盘符改为相对目录 |
| `run_backtest_8_12.py` | [run_backtest_8_12.py](run_backtest_8_12.py) · 本地盘符改为相对目录 |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `docker-compose.yml` | [docker-compose.yml](docker-compose.yml) |
| `pyproject.toml` | [pyproject.toml](pyproject.toml) |
| `test.sh` | [test.sh](test.sh) |
| `train.sh` | [train.sh](train.sh) |
| `uv.lock` | [uv.lock](uv.lock) |

<a id="code2"></a>

## 共享的 code2 脚本

| 原路径 | 当前文件 |
|---|---|
| `code2/src/config.py` | [code/src/transformer_code2/config.py](code/src/transformer_code2/config.py) |
| `code2/src/data_provider.py` | [code/src/data_provider.py](code/src/data_provider.py) |
| `code2/src/device_utils.py` | [code/src/device_utils.py](code/src/device_utils.py) |
| `code2/src/feature_scaler.py` | [code/src/feature_scaler.py](code/src/feature_scaler.py) |
| `code2/src/improved_pipeline.py` | [code/src/transformer_code2/improved_pipeline.py](code/src/transformer_code2/improved_pipeline.py) |
| `code2/src/model.py` | [code/src/model.py](code/src/transformer_master/model.py) |
| `code2/src/predict.py` | [code/src/transformer_code2/predict.py](code/src/transformer_code2/predict.py) |
| `code2/src/train.py` | [code/src/transformer_code2/train.py](code/src/transformer_code2/train.py) |
| `code2/src/utils.py` | [code/src/utils.py](code/src/utils.py) |

<a id="version-12"></a>

## THU-BDC2026-main

赛方的原始模型、配置与评测工具。这里标明来源，未计作个人模型改动。

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/baseline/config.py](code/src/baseline/config.py) |
| `code/src/model.py` | [code/src/baseline/model.py](code/src/baseline/model.py) |
| `code/src/predict.py` | [code/src/baseline/predict.py](code/src/baseline/predict.py) |
| `code/src/train.py` | [code/src/baseline/train.py](code/src/baseline/train.py) |
| `code/src/utils.py` | [code/src/baseline/utils.py](code/src/baseline/utils.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_baseline.py](code/src/scripts/split_train_test_baseline.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data.py](code/src/scripts/get_stock_data.py) |
| `test/score_docker.py` | [test/score_docker.py](test/score_docker.py) |
| `test/score_self.py` | [test/score_self.py](test/score_self.py) |
| `test/test.py` | [test/test.py](test/test.py) |
| `test/test_windows.py` | [test/test_windows.py](test/test_windows.py) |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `data/run.sh` | [environments/baseline/data/run.sh](environments/baseline/data/run.sh) |
| `docker-compose.yml` | [environments/baseline/docker-compose.yml](environments/baseline/docker-compose.yml) |
| `pyproject.toml` | [environments/baseline/pyproject.toml](environments/baseline/pyproject.toml) |
| `test.sh` | [environments/baseline/test.sh](environments/baseline/test.sh) |
| `train.sh` | [environments/baseline/train.sh](environments/baseline/train.sh) |
| `uv.lock` | [environments/baseline/uv.lock](environments/baseline/uv.lock) |

<a id="version-0"></a>

## Chronos

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/baseline/config.py](code/src/baseline/config.py) |
| `code/src/model.py` | [code/src/chronos/model.py](code/src/chronos/model.py) |
| `code/src/predict.py` | [code/src/baseline/predict.py](code/src/baseline/predict.py) |
| `code/src/train.py` | [code/src/chronos/train.py](code/src/chronos/train.py) |
| `code/src/utils.py` | [code/src/baseline/utils.py](code/src/baseline/utils.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_chronos.py](code/src/scripts/split_train_test_chronos.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data.py](code/src/scripts/get_stock_data.py) |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `data/run.sh` | [environments/gru/data/run.sh](environments/gru/data/run.sh) |
| `docker-compose.yml` | [environments/baseline/docker-compose.yml](environments/baseline/docker-compose.yml) |
| `pyproject.toml` | [environments/baseline/pyproject.toml](environments/baseline/pyproject.toml) |
| `test.sh` | [environments/baseline/test.sh](environments/baseline/test.sh) |
| `train.sh` | [environments/baseline/train.sh](environments/baseline/train.sh) |
| `uv.lock` | [environments/baseline/uv.lock](environments/baseline/uv.lock) |

<a id="version-7"></a>

## GRU网络

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/gru/config.py](code/src/gru/config.py) |
| `code/src/feature_engineering.py` | [code/src/gru/feature_engineering.py](code/src/gru/feature_engineering.py) |
| `code/src/model.py` | [code/src/gru/model.py](code/src/gru/model.py) |
| `code/src/predict.py` | [code/src/gru/predict.py](code/src/gru/predict.py) |
| `code/src/train.py` | [code/src/gru/train.py](code/src/gru/train.py) |
| `code/src/utils.py` | [code/src/gru/utils.py](code/src/gru/utils.py) |
| `code/src/__init__.py` | [code/src/__init__.py](code/src/__init__.py) |
| `add_sentiment_features.py` | [code/src/scripts/add_sentiment_features.py](code/src/scripts/add_sentiment_features.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_gru.py](code/src/scripts/split_train_test_gru.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data.py](code/src/scripts/get_stock_data.py) |
| `.dockerignore` | [environments/gru/.dockerignore](environments/gru/.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [environments/gru/Dockerfile](environments/gru/Dockerfile) |
| `data/run.sh` | [environments/gru/data/run.sh](environments/gru/data/run.sh) |
| `docker-compose.yml` | [environments/gru/docker-compose.yml](environments/gru/docker-compose.yml) |
| `init.sh` | [environments/gru/init.sh](environments/gru/init.sh) |
| `pyproject.toml` | [environments/gru/pyproject.toml](environments/gru/pyproject.toml) |
| `requirements.txt` | [environments/gru/requirements.txt](environments/gru/requirements.txt) |
| `test.sh` | [environments/gru/test.sh](environments/gru/test.sh) |
| `train.sh` | [environments/gru/train.sh](environments/gru/train.sh) |
| `uv.lock` | [environments/gru/uv.lock](environments/gru/uv.lock) |

<a id="version-2"></a>

## GRU+Lstm代码副本

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/gru_lstm_patchtst/config.py](code/src/gru_lstm_patchtst/config.py) |
| `code/src/feature_engineering.py` | [code/src/gru_lstm_patchtst/feature_engineering.py](code/src/gru_lstm_patchtst/feature_engineering.py) |
| `code/src/model-Lstm.py` | [code/src/gru_lstm_patchtst/model-Lstm.py](code/src/gru_lstm_patchtst/model-Lstm.py) |
| `code/src/model.py` | [code/src/gru_lstm_patchtst/model.py](code/src/gru_lstm_patchtst/model.py) |
| `code/src/predict.py` | [code/src/gru_lstm_patchtst/predict.py](code/src/gru_lstm_patchtst/predict.py) |
| `code/src/train-Lstm.py` | [code/src/gru_lstm_patchtst/train-Lstm.py](code/src/gru_lstm_patchtst/train-Lstm.py) |
| `code/src/train.py` | [code/src/gru_lstm_patchtst/train.py](code/src/gru_lstm_patchtst/train.py) |
| `code/src/utils.py` | [code/src/gru_lstm_patchtst/utils.py](code/src/gru_lstm_patchtst/utils.py) |
| `code/src/__init__.py` | [code/src/__init__.py](code/src/__init__.py) |

<a id="version-3"></a>

## GRU+XGBoost

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/gru_xgboost/config.py](code/src/gru_xgboost/config.py) |
| `code/src/model.py` | [code/src/gru_xgboost/model.py](code/src/gru_xgboost/model.py) |
| `code/src/predict.py` | [code/src/gru_xgboost/predict.py](code/src/gru_xgboost/predict.py) |
| `code/src/train.py` | [code/src/gru_xgboost/train.py](code/src/gru_xgboost/train.py) |
| `code/src/utils.py` | [code/src/gru_xgboost/utils.py](code/src/gru_xgboost/utils.py) |
| `code/src/__init__.py` | [code/src/__init__.py](code/src/__init__.py) |
| `add_sentiment_features.py` | [code/src/scripts/add_sentiment_features_gru_xgboost.py](code/src/scripts/add_sentiment_features_gru_xgboost.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_gru_xgboost.py](code/src/scripts/split_train_test_gru_xgboost.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data_gru_xgboost.py](code/src/scripts/get_stock_data_gru_xgboost.py) |
| `ifin_data.py` | [code/src/scripts/ifin_data.py](code/src/scripts/ifin_data.py) · 清空登录参数 |
| `.dockerignore` | [environments/gru/.dockerignore](environments/gru/.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [environments/gru/Dockerfile](environments/gru/Dockerfile) |
| `data/run.sh` | [environments/gru/data/run.sh](environments/gru/data/run.sh) |
| `docker-compose.yml` | [environments/gru/docker-compose.yml](environments/gru/docker-compose.yml) |
| `init.sh` | [environments/gru/init.sh](environments/gru/init.sh) |
| `pyproject.toml` | [environments/baseline/pyproject.toml](environments/baseline/pyproject.toml) |
| `requirements.txt` | [environments/gru/requirements.txt](environments/gru/requirements.txt) |
| `test.sh` | [environments/gru/test.sh](environments/gru/test.sh) |
| `train.sh` | [environments/gru/train.sh](environments/gru/train.sh) |
| `uv.lock` | [environments/gru_xgboost/uv.lock](environments/gru_xgboost/uv.lock) |

<a id="version-4"></a>

## GRU+XGBoost - Claude修改

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/gru_xgboost_revised/config.py](code/src/gru_xgboost_revised/config.py) |
| `code/src/model.py` | [code/src/gru_xgboost_revised/model.py](code/src/gru_xgboost_revised/model.py) |
| `code/src/predict.py` | [code/src/gru_xgboost_revised/predict.py](code/src/gru_xgboost_revised/predict.py) |
| `code/src/train.py` | [code/src/gru_xgboost_revised/train.py](code/src/gru_xgboost_revised/train.py) |
| `code/src/utils.py` | [code/src/gru_xgboost_revised/utils.py](code/src/gru_xgboost_revised/utils.py) |
| `code/src/__init__.py` | [code/src/__init__.py](code/src/__init__.py) |
| `add_sentiment_features.py` | [code/src/scripts/add_sentiment_features_gru_xgboost_revised.py](code/src/scripts/add_sentiment_features_gru_xgboost_revised.py) |
| `code/src/merge_hk_data.py` | [code/src/scripts/merge_hk_data.py](code/src/scripts/merge_hk_data.py) |
| `code/src/merge_northbound.py` | [code/src/scripts/merge_northbound.py](code/src/scripts/merge_northbound.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_gru_xgboost_revised.py](code/src/scripts/split_train_test_gru_xgboost_revised.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data_gru_xgboost_revised.py](code/src/scripts/get_stock_data_gru_xgboost_revised.py) |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `docker-compose.yml` | [environments/gru_xgboost_revised/docker-compose.yml](environments/gru_xgboost_revised/docker-compose.yml) |
| `init.sh` | [environments/gru_xgboost_revised/init.sh](environments/gru_xgboost_revised/init.sh) |
| `pyproject.toml` | [environments/gru_xgboost_revised/pyproject.toml](environments/gru_xgboost_revised/pyproject.toml) |
| `test.sh` | [environments/baseline/test.sh](environments/baseline/test.sh) |
| `train.sh` | [environments/baseline/train.sh](environments/baseline/train.sh) |
| `uv.lock` | [environments/gru_xgboost_revised/uv.lock](environments/gru_xgboost_revised/uv.lock) |

<a id="version-5"></a>

## GRU+Xgboost(升维）

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/gru_xgboost_rank/config.py](code/src/gru_xgboost_rank/config.py) |
| `code/src/config_rank.py` | [code/src/gru_xgboost_rank/config_rank.py](code/src/gru_xgboost_rank/config_rank.py) |
| `code/src/feature_engineering.py` | [code/src/gru_xgboost_rank/feature_engineering.py](code/src/gru_xgboost_rank/feature_engineering.py) |
| `code/src/model.py` | [code/src/gru_xgboost_rank/model.py](code/src/gru_xgboost_rank/model.py) |
| `code/src/predict.py` | [code/src/gru_xgboost_rank/predict.py](code/src/gru_xgboost_rank/predict.py) |
| `code/src/predict_rank.py` | [code/src/gru_xgboost_rank/predict_rank.py](code/src/gru_xgboost_rank/predict_rank.py) |
| `code/src/train.py` | [code/src/gru_xgboost_rank/train.py](code/src/gru_xgboost_rank/train.py) |
| `code/src/train_rank.py` | [code/src/gru_xgboost_rank/train_rank.py](code/src/gru_xgboost_rank/train_rank.py) |
| `code/src/utils.py` | [code/src/gru_xgboost_rank/utils.py](code/src/gru_xgboost_rank/utils.py) |
| `code/src/utils_rank.py` | [code/src/gru_xgboost_rank/utils_rank.py](code/src/gru_xgboost_rank/utils_rank.py) |
| `code/src/__init__.py` | [code/src/__init__.py](code/src/__init__.py) |
| `code/src/set_seed.py` | [code/src/set_seed.py](code/src/set_seed.py) |
| `code/src/format_hk_data.py` | [code/src/scripts/format_hk_data.py](code/src/scripts/format_hk_data.py) |
| `code/src/merge_hk_data.py` | [code/src/scripts/merge_hk_data_gru_xgboost_rank.py](code/src/scripts/merge_hk_data_gru_xgboost_rank.py) |
| `code/src/merge_northbound.py` | [code/src/scripts/merge_northbound_gru_xgboost_rank.py](code/src/scripts/merge_northbound_gru_xgboost_rank.py) |
| `data/change_format_hk.py` | [code/src/scripts/change_format_hk.py](code/src/scripts/change_format_hk.py) |
| `data/change_format_hs.py` | [code/src/scripts/change_format_hs.py](code/src/scripts/change_format_hs.py) |
| `data/change_format_nb.py` | [code/src/scripts/change_format_nb.py](code/src/scripts/change_format_nb.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_gru_xgboost_revised.py](code/src/scripts/split_train_test_gru_xgboost_revised.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data_gru_xgboost_rank.py](code/src/scripts/get_stock_data_gru_xgboost_rank.py) |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `data/run.sh` | [environments/gru/data/run.sh](environments/gru/data/run.sh) |
| `docker-compose.yml` | [environments/baseline/docker-compose.yml](environments/baseline/docker-compose.yml) |
| `pyproject.toml` | [environments/gru_xgboost_revised/pyproject.toml](environments/gru_xgboost_revised/pyproject.toml) |
| `test.sh` | [environments/baseline/test.sh](environments/baseline/test.sh) |
| `train.sh` | [environments/baseline/train.sh](environments/baseline/train.sh) |
| `uv.lock` | [environments/gru_xgboost_revised/uv.lock](environments/gru_xgboost_revised/uv.lock) |

<a id="version-6"></a>

## GRU+Xgboost(升维） - 副本

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/gru_xgboost_device/config.py](code/src/gru_xgboost_device/config.py) |
| `code/src/device_utils.py` | [code/src/gru_xgboost_device/device_utils.py](code/src/gru_xgboost_device/device_utils.py) |
| `code/src/feature_engineering.py` | [code/src/gru_xgboost_device/feature_engineering.py](code/src/gru_xgboost_device/feature_engineering.py) |
| `code/src/model.py` | [code/src/gru_xgboost_revised/model.py](code/src/gru_xgboost_revised/model.py) |
| `code/src/predict.py` | [code/src/gru_xgboost_device/predict.py](code/src/gru_xgboost_device/predict.py) |
| `code/src/train.py` | [code/src/gru_xgboost_device/train.py](code/src/gru_xgboost_device/train.py) |
| `code/src/utils.py` | [code/src/gru_xgboost_device/utils.py](code/src/gru_xgboost_device/utils.py) |
| `code/src/__init__.py` | [code/src/__init__.py](code/src/__init__.py) |
| `code/src/merge/format_hk_data.py` | [code/src/scripts/format_hk_data.py](code/src/scripts/format_hk_data.py) |
| `code/src/merge/merge_hk_data.py` | [code/src/scripts/merge_hk_data_gru_xgboost_device.py](code/src/scripts/merge_hk_data_gru_xgboost_device.py) |
| `code/src/merge/merge_northbound.py` | [code/src/scripts/merge_northbound_gru_xgboost_rank.py](code/src/scripts/merge_northbound_gru_xgboost_rank.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_transformer_master.py](code/src/scripts/split_train_test_transformer_master.py) |
| `get_stock_data_tushare.py` | [code/src/scripts/get_stock_data_tushare_gru_xgboost_device.py](code/src/scripts/get_stock_data_tushare_gru_xgboost_device.py) |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `docker-compose.yml` | [environments/gru_xgboost_device/docker-compose.yml](environments/gru_xgboost_device/docker-compose.yml) |
| `pyproject.toml` | [environments/gru_xgboost_device/pyproject.toml](environments/gru_xgboost_device/pyproject.toml) |
| `test.sh` | [environments/gru_xgboost_device/test.sh](environments/gru_xgboost_device/test.sh) |
| `train.sh` | [environments/gru_xgboost_device/train.sh](environments/gru_xgboost_device/train.sh) |
| `uv.lock` | [environments/gru_xgboost_device/uv.lock](environments/gru_xgboost_device/uv.lock) |

<a id="version-8"></a>

## Lstm+Xgboost

| 原路径 | 当前文件 |
|---|---|
| `code/src/config_rank.py` | [code/src/lstm_xgboost/config_rank.py](code/src/lstm_xgboost/config_rank.py) |
| `code/src/feature_engineering.py` | [code/src/lstm_xgboost/feature_engineering.py](code/src/lstm_xgboost/feature_engineering.py) |
| `code/src/model.py` | [code/src/lstm_xgboost/model.py](code/src/lstm_xgboost/model.py) |
| `code/src/predict_lstm.py` | [code/src/lstm_xgboost/predict_lstm.py](code/src/lstm_xgboost/predict_lstm.py) |
| `code/src/train_lstm_pipeline.py` | [code/src/lstm_xgboost/train_lstm_pipeline.py](code/src/lstm_xgboost/train_lstm_pipeline.py) |
| `code/src/utils_lstm.py` | [code/src/lstm_xgboost/utils_lstm.py](code/src/lstm_xgboost/utils_lstm.py) |
| `code/src/set_seed.py` | [code/src/set_seed.py](code/src/set_seed.py) |
| `code/src/format_hk_data.py` | [code/src/scripts/format_hk_data.py](code/src/scripts/format_hk_data.py) |
| `code/src/merge_hk_data.py` | [code/src/scripts/merge_hk_data_lstm_xgboost.py](code/src/scripts/merge_hk_data_lstm_xgboost.py) |
| `code/src/merge_northbound.py` | [code/src/scripts/merge_northbound_gru_xgboost_rank.py](code/src/scripts/merge_northbound_gru_xgboost_rank.py) |
| `data/change_format_hk.py` | [code/src/scripts/change_format_hk_lstm_xgboost.py](code/src/scripts/change_format_hk_lstm_xgboost.py) |
| `data/change_format_hs.py` | [code/src/scripts/change_format_hs.py](code/src/scripts/change_format_hs.py) |
| `data/change_format_nb.py` | [code/src/scripts/change_format_nb.py](code/src/scripts/change_format_nb.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_gru_xgboost_revised.py](code/src/scripts/split_train_test_gru_xgboost_revised.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data_lstm_xgboost.py](code/src/scripts/get_stock_data_lstm_xgboost.py) |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `data/run.sh` | [environments/gru/data/run.sh](environments/gru/data/run.sh) |
| `docker-compose.yml` | [environments/baseline/docker-compose.yml](environments/baseline/docker-compose.yml) |
| `pyproject.toml` | [environments/gru_xgboost_revised/pyproject.toml](environments/gru_xgboost_revised/pyproject.toml) |
| `test.sh` | [environments/baseline/test.sh](environments/baseline/test.sh) |
| `train.sh` | [environments/baseline/train.sh](environments/baseline/train.sh) |
| `uv.lock` | [environments/gru_xgboost_revised/uv.lock](environments/gru_xgboost_revised/uv.lock) |

<a id="version-14"></a>

## 官方目录中的同名嵌套副本

嵌套目录的核心与外层相同，另留其数据下载脚本。

| 原路径 | 当前文件 |
|---|---|
| `code/src/config.py` | [code/src/baseline/config.py](code/src/baseline/config.py) |
| `code/src/model.py` | [code/src/baseline/model.py](code/src/baseline/model.py) |
| `code/src/predict.py` | [code/src/baseline/predict.py](code/src/baseline/predict.py) |
| `code/src/train.py` | [code/src/baseline/train.py](code/src/baseline/train.py) |
| `code/src/utils.py` | [code/src/baseline/utils.py](code/src/baseline/utils.py) |
| `data/split_train_test.py` | [code/src/scripts/split_train_test_baseline.py](code/src/scripts/split_train_test_baseline.py) |
| `get_stock_data.py` | [code/src/scripts/get_stock_data_baseline_nested.py](code/src/scripts/get_stock_data_baseline_nested.py) |
| `.dockerignore` | [.dockerignore](.dockerignore) |
| `.python-version` | [.python-version](.python-version) |
| `Dockerfile` | [Dockerfile](Dockerfile) |
| `data/run.sh` | [environments/baseline/data/run.sh](environments/baseline/data/run.sh) |
| `docker-compose.yml` | [environments/baseline/docker-compose.yml](environments/baseline/docker-compose.yml) |
| `pyproject.toml` | [environments/baseline/pyproject.toml](environments/baseline/pyproject.toml) |
| `test.sh` | [environments/baseline/test.sh](environments/baseline/test.sh) |
| `train.sh` | [environments/baseline/train.sh](environments/baseline/train.sh) |
| `uv.lock` | [environments/baseline/uv.lock](environments/baseline/uv.lock) |
