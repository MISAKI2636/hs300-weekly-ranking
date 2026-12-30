# HS300 来源与整合

[项目首页](README.md) · [逐文件对照](docs/migration-files.tsv) · [版本索引](VERSIONS.md) · [评分说明](docs/scoring.md)

**唯一活动项目为 `hs300-weekly-ranking`。** 研究代码、工程入口、评分与结果已在本地主仓整合；旧工程仓首页改为迁移入口，原文件与提交历史保留。整合采用文件迁入、重复模块复用与版本归档，不改写两仓 Git 历史。

本地交付可独立使用，远端发布尚待所有者确认；此状态不表示已执行 GitHub 归档。来源提交：

- 主仓基线：`6c0d149728d8e339e2af13f81981be91a7721658`（`main`）。
- 工程仓：[`49acfd52792f4465827d1ef3f68b5dbeb72aea4a`](https://github.com/MISAKI2636/Quantitative-Stock-Forecasting-hs300/tree/49acfd52792f4465827d1ef3f68b5dbeb72aea4a)（`master`）。
- 已提供的后续开发快照：基于 `ec774bd931ad9e864a81385cefe91ca1ebfbc37d`，含未提交改动。保留本次工作开始时的新版模型；不把该提交声称为所有新增文件的精确版本。新增报告保存在 `docs/results/`，运行不会覆盖。

## New 开发版为当前实现

New 的全部 12 个 Python 源文件及 7 个评分／环境文件已逐项核对：[路径、双方哈希与差异分类](docs/new-source-files.tsv)。模型与训练的格式差异不改变语法树；主流程保留本次修复的 CLI 解析。`New - 副本` 未作为当前来源。

新展示页使用 [New 原始评分与十折摘要](docs/results/new-results.md)，原工程仓十组实验移入历史资料。历史默认分 `0.15065719531615607` 保留测试日期、权重和原文行号；不会把累计收益改名为最终得分。

## 去重和保留依据

主仓基线与工程仓的 `model.py`、`train.py`、`predict.py`、`improved_pipeline.py` 统一换行后完全相同。当前默认入口已换为后续开发版，故把四份旧核心文件保存在已有的 `code/src/transformer_master/` 历史版本中。工程仓 `code2` 的四份独有入口对应 `code/src/transformer_code2/`，共用模块仍只保留一份；该历史模型复用 `transformer_master/model.py`，避免错误引用新增 K 线注意力模型。还原历史版本时按版本索引复制必要共用模块到独立目录。

| 材料 | 整合结果 |
|---|---|
| GUIDE、环境和评分 | 根 GUIDE 改为当前目录与参数；环境文件复用；新增 `docs/scoring.md` |
| 日期切分 | `code/src/scripts/split_train_test.py`；外部回测已改用该路径；旧日期配置保留在历史变体 |
| 回测脚本 | 保留主仓相对路径版本；仍会写配置，需隔离运行 |
| 十组历史报告 | `docs/results/legacy-experiments.md` 完整保留，TSV 与绘图按原表生成 |
| 两周日志 | `docs/results/weekly-ranks.tsv` 保留参数、分数、失败与重评分标记，不复制盘符和持仓输出 |
| 早期记录 | `docs/results/legacy-notes.md` 与 `legacy-sweep.tsv`，不混入配对排名 |
| 后续十折摘要 | `docs/results/stage2-summary.tsv` 保留十二行数值精度；与历史十组独立呈现 |
| 截图、黑名单、镜像名单、临时修改脚本 | 不迁入：本机信息、个股配置或运行副作用不构成结果证据；逐项见对照表 |

未改变作者与上游归属：本人实验、团队提交、THU-BDC2026 基线与 Amazon Chronos 分开说明。原来源未提供根级统一许可证，不补造授权；保留原文件注释及现有组件许可，分发须遵循各自权利条件。

## 本次工程修正

二阶段入口实际解析纯推理参数，未知参数报错；`test.sh` 缺权重时停止。日期切分拒绝交叠区间，保留代码前导零。各版本训练逻辑与实验结果没有为展示效果重新调参。

## 无旧仓的离线验证

```bash
python docs/results/plot_new_results.py
python validation/recompute.py
python docs/results/plot_hs300_ranks.py docs/results/weekly-ranks.tsv --out docs/figures/hs300-ranks.png
python docs/results/plot_tradeoff.py
python docs/results/plot_rank_attention.py --out docs/figures/rank-attention.png
python examples/verify_cpu_mask.py
```

前五步只需要已归档文本、TSV 与 Matplotlib；CPU 验证需要 NumPy、PyTorch。都不读取旧仓、行情或权重。详细逐路径状态、SHA-256 和取舍见 [migration-files.tsv](docs/migration-files.tsv)。
