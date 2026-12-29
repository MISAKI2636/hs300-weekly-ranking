# 辅助数据脚本（历史）

本目录归档了比赛过程中使用的**数据获取、格式转换、切分与特征补充**脚本。
这些脚本都是可直接运行的独立入口（非被导入模块），按文件名前缀分组：

- `get_stock_data*.py` / `ifin_data.py` —— 从 tushare / akshare / baostock 等源获取行情
- `split_train_test*.py` —— 按日期切分训练 / 测试集
- `change_format*.py` / `format_hk_data.py` / `merge_hk_data*.py` / `merge_northbound*.py` —— 港股、北向等数据格式转换与合并
- `add_sentiment_features*.py` —— 补充情绪等外部特征

各脚本与实验版本的对应关系见根目录 [VERSIONS.md](../../VERSIONS.md)。
主流程（Transformer 训练 + XGBoost 二次排序）位于 `code/src/` 顶层。
