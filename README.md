# 沪深 300 周度排序与两阶段选股

给定截至交易日 T 的日线记录，模型对同一交易日的股票打分，选出至多 5 只并分配权重。监督目标是 T+1 开盘至 T+5 开盘的相对涨幅。这个项目来自 2026 年大数据挑战赛。我设计和比较了多条建模路线，使用 Codex 辅助实现，队友继续调优比赛提交。这里整理的是我保留的最终开发版本。

**最快验证**只需要 CPU 和合成数据。另有一条 GPU 路线，用比赛基线恢复 Transformer，再将模型分数交给二阶段排序器。两条路线都有独立的小规模测试。

## 先跑通训练和预测

在仓库根目录使用独立的 Python 环境。以下命令基于本机 Python 3.13.9 的测试，依赖文件列出建议范围。

```bash
python -m pip install -r requirements.txt
python -B demo.py
```

[测试脚本](demo.py) 在临时目录生成 16 只虚拟股票的 240 个交易日记录，跑两折、每折最多 5 轮的 XGBoost 实验。它删除第一次预测文件，再加载刚训练的模型，检查两份输出逐字节一致、股票代码唯一、权重非负且合计为 1。成功时最后一行以 `PASS` 开头。

### 换成本地数据

将有使用权的 UTF-8 日线表放在 `data/train.csv`。每行对应一只股票的一个交易日。列名及格式见 [generate](demo.py)，代码按字符串读取，日期用 YYYY-MM-DD，涨跌幅等百分数用百分点表示。

```text
股票代码,日期,开盘,收盘,最高,最低,成交量,成交额,振幅,涨跌额,换手率,涨跌幅
```

```bash
python code/src/improved_pipeline.py --stage1-source tabular --backend xgboost --n-folds 2 --max-iter 5
python code/src/improved_pipeline.py --stage1-source tabular --backend xgboost --n-folds 2 --max-iter 5 --predict-only
```

本次用 300 只股票、257,447 行本地记录完成上述缩短流程，重载结果一致。去掉 `--n-folds 2 --max-iter 5` 可使用[配置](code/src/config.py)中的训练规模。预测写入 `output/result.csv`，列为 `stock_id,weight`，实验记录在 `logs/`。不同实验请分开保存输出，只加载自己生成的可信模型。

## Transformer 与二阶段排序

上游为 **THU-BigDataCompetition-2026-baseline**。本仓库提供[团队改动](transformer_changes.json)和[恢复工具](restore_transformer.py)。需自行取得相匹配的比赛基线，根目录下应有 `code/src/`。工具会核对四个输入与四个输出的 SHA-256，版本不同会停止。未随仓库分发第三方基线、行情或权重。

先准备支持 CUDA 的 PyTorch 环境。下面以相邻目录 `../THU-BDC2026-main` 为例，可替换为自己的基线路径。

```bash
python -m pip install -r requirements-transformer.txt
python -B demo_transformer.py ../THU-BDC2026-main
```

[GPU 测试](demo_transformer.py) 在临时目录中恢复代码，使用 16 只虚拟股票、360 个交易日，训练 1 轮并执行两次预测，分别检查原生预测和接入二阶段后的输出。已在 PyTorch 2.6.0、CUDA 12.4、8 GB 显存环境通过。60 日窗口会留下预热缺口，过短的输入可能触发 80% 分数覆盖率检查。

准备本地行情后，可按比赛 GUIDE 的入口训练。默认配置需要 NVIDIA GPU，训练 50 轮，**未在本次整理中完整重跑**。最后一步会更新前一步的结果文件。

```bash
python restore_transformer.py ../THU-BDC2026-main
python code/src/train.py
python code/src/predict.py
python code/src/improved_pipeline.py --stage1-source transformer
```

## 如何判断改动有效

- [主流程](code/src/improved_pipeline.py) 负责生成标签、拼接第一阶段得分、按日期滚动验证和分配权重。整理时修复了命令行参数未生效的问题，补充了两个演示和恢复工具。
- Transformer 融合排序、收益和头部分类分数。二阶段折间默认隔离 5 个交易日。**同一个模型回填历史得分可能泄漏未来信息**，折间隔离无法消除这种偏差。严谨比较需要逐折只用过去数据拟合第一阶段，再通过 `--stage1-score-path` 提供样本外的 `日期,股票代码,stage1_score`。
- [九次历史实验](validation/README.md) 展示窗口和随机种子的影响。这些记录来自早期实验，不能用来报告本版性能。本次测试只检查执行流程，未验证实际收益或比赛排名。

依赖与比赛材料各自适用原有许可和使用条款。此处仅展示研究实现。
