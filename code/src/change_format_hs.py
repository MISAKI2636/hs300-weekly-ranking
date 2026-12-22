import pandas as pd
import numpy as np

# 1. 读取 iFinD 导出的数据
file_path = 'data/沪深.xlsx' # 替换为你的文件路径
df_raw = pd.read_excel(file_path, header=[0, 2], index_col=0)

# 2. 宽表转长表 (Stacking)
df_long = df_raw.stack(level=0).reset_index()
df_long.rename(columns={df_long.columns[0]: '日期', df_long.columns[1]: '股票代码'}, inplace=True)

# 3. 数据清洗与格式统一
# 去除股票代码的 '.SH' 或 '.SZ' 后缀，提取纯数字代码
df_long['股票代码'] = df_long['股票代码'].astype(str).str.split('.').str[0]

# —————— 🌟 你的修改点在这里 🌟 ——————
# 强制补齐 6 位字符串，解决如 平安银行(1 -> 000001) 的问题
df_long['股票代码'] = df_long['股票代码'].str.zfill(6)
# ————————————————————————————————————

rename_map = {
    '开盘价': '开盘',
    '收盘价': '收盘',
    '最高价': '最高',
    '最低价': '最低',
    '涨跌': '涨跌额'
}
df_long.rename(columns=rename_map, inplace=True)

# 4. 【废弃无效代码】振幅字段未在模型中使用,无需计算
# config_rank.py 的 LSTM_FEATURES 不包含"振幅",删除此危险计算避免除零错误

# 5. 调整列的顺序,完全对齐官方 Baseline
# 注意:移除了"振幅"列,因为模型不使用该特征
target_columns = [
    '股票代码', '日期', '开盘', '收盘', '最高', '最低', 
    '成交量', '成交额', '涨跌额', '换手率', '涨跌幅'
]

df_final = df_long[target_columns].copy()

# 6. 导出为最终可用的 CSV 文件
output_path = 'data/hs300_stock.csv'
df_final.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"数据转换成功！已保存至 {output_path}")