# 训练与推理指南

[返回项目首页](README.md) · [默认配置](code/src/config.py) · [滚动验证记录](docs/results/walk-forward.md) · [时间切分说明](docs/method.md)

以下命令从仓库根目录执行，建议在独立副本中运行。二阶段训练会更新模型、日志和报告文件，多个预测入口会写入同一份 `output/result.csv`。

## 环境

[pyproject.toml](pyproject.toml) 使用 Python 3.10–3.12，默认 PyTorch 源对应 CUDA。训练配置要求可用的 NVIDIA GPU。TA-Lib 用于技术指标，默认二阶段另需 XGBoost，导出 Markdown 报告需要 tabulate。

```bash
uv sync --frozen
uv pip install xgboost tabulate
```

Linux 使用 `source .venv/bin/activate` 激活环境，Windows PowerShell 使用 `.\\.venv\\Scripts\\Activate.ps1`。以下步骤使用该环境中的 Python。

## 行情与时间切分

准备有权使用的 `data/stock_data.csv`，每行对应一只股票的一个交易日，保留股票代码的前导零。字段见[行情说明](data/README.md)。

```text
股票代码,日期,开盘,收盘,最高,最低,成交量,成交额,振幅,涨跌额,换手率,涨跌幅
```

已有 `data/train.csv` 与 `data/test.csv` 时可跳过切分。使用 [Tushare 下载脚本](code/src/scripts/get_stock_data_tushare.py) 时，凭据通过环境变量 `TUSHARE_TOKEN` 提供。[数据接口](code/src/data_provider.py) 默认读取本地快照。可选输入包括 `data/news_features.csv` 和 `data/blacklist.csv`。

[切分脚本](code/src/scripts/split_train_test.py) 按日期范围生成训练表和测试表。以下日期仅示范命令格式，实际区间需覆盖相应交易日，并避开方案选择与最终评分用到的日期。

```bash
python code/src/scripts/split_train_test.py --input data/stock_data.csv --output-dir data --train-start 2023-01-01 --train-end 2026-05-31 --test-start 2026-06-01 --test-end 2026-06-05
```

标签使用未来开盘价，跨区间时还需检查每条标签的实际结束日。

## 训练和预测

先训练第一阶段，再执行二阶段验证和预测：

```bash
python code/src/train.py
python code/src/improved_pipeline.py
```

1. [Stage1 训练](code/src/train.py) 用 Transformer 编码 60 日历史，把 `best_model.pth`、`scaler.pkl`、`config.json` 和 `final_score.txt` 保存到 `model/60_158+39/`。Stage1 分数把候选收窄到 [candidate_size=200](code/src/config.py)。
2. [Stage2 入口](code/src/improved_pipeline.py) 加载上游权重，构造 [市场状态门控因子注意力](code/src/improved_pipeline.py) 与 57 个 `lean_stage1_raw` 特征，训练排序、回撤门、位置、回归四个 XGBoost 头。
3. [滚动验证](code/src/improved_pipeline.py) 默认 [n_folds=10](code/src/config.py)、[fold_step=15](code/src/config.py)，按 [portfolio_return](code/src/config.py) 选型。逐折明细和汇总写到 `logs/improved_rank_attention/`，自动报告写到 `experiments_rank_attention.md`。

### 仅推理

保留第一阶段权重和预处理文件，以及 `model/improved_rank_attention/` 下的 `model_bundle.pkl`、`selected_config.json`。只加载来自可信来源的模型文件。

```bash
python code/src/improved_pipeline.py --predict-only --no-auto-train-if-missing
```

[参数读取逻辑](code/src/improved_pipeline.py) 以配置字典为默认值，显式解析推理和路径参数，未知参数会报错。`--no-auto-train-if-missing` 保证缺模型时停止。只有明确需要补训时才使用 `--auto-train-if-missing`。

### 输出与本地评分

`output/result.csv` 包含 `stock_id` 和 `weight` 两列，最多 5 行；`output/next_week_prediction.csv` 带日期、股票名和分头预测明细。评分脚本检查权重和是否落在 0 到 1 之间。

准备好 `data/test.csv`，从仓库根目录运行下列命令。本地参考分输出至 `temp/tmp.csv`。

```bash
python -c "from pathlib import Path; Path('temp').mkdir(exist_ok=True)"
python test/score_self.py
```

## 选模与回测

十折 walk-forward 以各折组合收益为基础，最终按 [portfolio_return](code/src/improved_pipeline.py) 选择方案。`win_rate` 是正收益窗口占比，`worst_window_score` 是窗口收益最小值，`robust_score` 与 `selection_score` 是另两套加权分，仅用于观察，不参与最终选型。

[通用回测](run_backtest.py) · [分段回测一](run_backtest_8_12.py) · [分段回测二](run_backtest_15_19.py) · [Stage2 超参搜索](code/src/tune_stage2.py) · [保守版搜索](code/src/tune_stage2_conservative.py)

回测脚本可能改写配置和预测结果，运行前应隔离不同实验的输入和输出，保留原始权重与日志。历史回测记录与跨周排名见[滚动验证记录](docs/results/walk-forward.md)。

## 赛事容器

[Dockerfile](Dockerfile) 和 [Compose 配置](docker-compose.yml) 保留了比赛环境。Compose 将 `data/`、`test/output/` 和 `temp/` 挂载进容器，默认执行 `test.sh`。构建前需核对二阶段依赖、模型文件和预测模式，排除不应进入镜像的本地数据。原配置启用特权模式，批量评测脚本会操作临时目录。仅在隔离环境中使用可信镜像。

[Linux 评测脚本](test/test.py) · [Windows 评测脚本](test/test_windows.py) · [本地评分逻辑](test/score_self.py)

## 与工程仓库的关系

本仓库是整合后的主仓库。原 [Quantitative-Stock-Forecasting-hs300](https://github.com/MISAKI2636/Quantitative-Stock-Forecasting-hs300) 的工程材料已按[MIGRATION.md](MIGRATION.md) 迁入，旧仓保留历史；最终代码来自本地 已提供的本地开发快照。两仓共用文件的对照与版本索引见 [VERSIONS.md](VERSIONS.md)。
