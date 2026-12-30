# 行情与特征处理脚本

[项目首页](../../../README.md) · [输入字段](../../../data/README.md) · [版本与文件对照](../../../VERSIONS.md)

本目录收录不同实验版本的数据获取、格式转换和日期切分脚本。主流程位于 [code/src](..)，各实验对应的脚本可按[版本索引](../../../VERSIONS.md)查找。

| 任务 | 脚本 |
|---|---|
| 获取行情 | `get_stock_data*.py`、`ifin_data.py`，涉及 Tushare、AkShare、Baostock 等数据源 |
| 切分训练集和测试集 | [split_train_test.py](split_train_test.py) 及各历史版本 |
| 转换和合并外部数据 | `change_format*.py`、`format_hk_data.py`、`merge_hk_data*.py`、`merge_northbound*.py` |
| 补充情绪特征 | `add_sentiment_features*.py` |

各版本使用的字段、日期范围和相对路径有差异。运行前应核对输入和输出位置，使用有权访问的数据源。
