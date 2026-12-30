# 本地评分与运行产物

[运行指南](../GUIDE.md) · [评分实现](../test/score_self.py) · [日期切分](../code/src/scripts/split_train_test.py)

在有权使用的 `data/test.csv` 上对 `output/result.csv` 评分，输入为 `stock_id,weight`，最多五行；代码应保留六位股票代码。`python test/score_self.py` 会写 `temp/tmp.csv`。该本地分数不同于 Stage1 历史选模的 `submission_score`、窗口收益和 Stage2 的两类综合分，不交叉换算。

历史容器评测说明见 [原赛事说明](https://github.com/MISAKI2636/Quantitative-Stock-Forecasting-hs300/blob/49acfd52792f4465827d1ef3f68b5dbeb72aea4a/test/赛事方测试方法.md)。本仓保留评测代码，容器镜像、参赛队镜像清单与成绩文件不迁入；`test.sh` 仅推理，不自动补训。

日期切分以仓库根目录为默认工作目录，可显式指定输入和输出目录。必须 `train_start ≤ train_end < test_start ≤ test_end`；前导零按字符串保留。标签的未来终点还需独立执行 embargo 审计，日期不重叠本身不保证折外性。
