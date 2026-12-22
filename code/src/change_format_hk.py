import pandas as pd
import numpy as np

def convert_stock_data(input_file, output_file):
    print(f"正在读取文件: {input_file} ...")
    
    # 1. 读取数据
    # 假设输入的是 Excel 文件。header=[0, 1] 表示前两行是表头（股票代码 和 指标），index_col=0 表示第一列（日期）是索引。
    # pandas 会自动处理 Excel 中合并单元格带来的表头问题。
    df = pd.read_excel(input_file, header=[0, 1], index_col=0)
    
    # 2. 核心转换：将第一层表头（股票代码）转换成行索引 (Stack)
    # 转换后，行索引将变为 (日期, 股票代码)，列名变为各项指标（开盘价、收盘价等）
    df_long = df.stack(level=0)
    
    # 重置索引，让“日期”和“股票代码”变成普通的列
    df_long.index.names = ['日期', '股票代码']
    df_long = df_long.reset_index()
    
    # 3. 数据清洗与格式化
    # 3.1 格式化股票代码：去掉 '.HK'，并将数字左边补零至 6 位 (匹配你图二的 000001)
    df_long['股票代码'] = df_long['股票代码'].astype(str).str.replace('.HK', '', regex=False).str.zfill(6)
    
    # 3.2 格式化日期：确保日期格式为 YYYY-MM-DD
    df_long['日期'] = pd.to_datetime(df_long['日期']).dt.strftime('%Y-%m-%d')
    
    # 4. 列名重命名
    # 将原表中的带有“价”字的列名等转换为目标列名
    rename_dict = {
        '开盘价': '开盘',
        '收盘价': '收盘',
        '最高价': '最高',
        '最低价': '最低',
        '涨跌': '涨跌额'
    }
    df_long = df_long.rename(columns=rename_dict)
    
    # 5. 调整列的顺序
    # 按照你图二所示的标准顺序排列
    target_columns = [
        '股票代码', '日期', '开盘', '收盘', '最高', '最低', 
        '成交量', '成交额', '涨跌额', '换手率', '涨跌幅'
    ]
    
    # 过滤掉可能不存在的列，防止报错，并按需排序
    final_columns = [col for col in target_columns if col in df_long.columns]
    df_long = df_long[final_columns]
    
    # (可选) 处理可能因为宽表堆叠产生的全空行或包含 NaN 的行
    df_long = df_long.dropna(subset=['开盘', '收盘'], how='all')
    
    # 6. 导出为 CSV
    print(f"正在保存至: {output_file} ...")
    # 使用 utf-8-sig 编码防止在 Windows/Excel 中打开 CSV 出现中文乱码
    df_long.to_csv(output_file, index=False, encoding='utf-8-sig')
    print("转换完成！")

# ==========================================
# 运行示例
# 请将 'input_data.xlsx' 替换为你实际的源文件路径
# 如果你的源文件是 csv格式，请将读取部分改为 pd.read_csv('...', header=[0, 1], index_col=0)
# ==========================================
if __name__ == "__main__":
    input_filename = 'data/港股.xlsx'  # 替换为你的输入文件
    output_filename = 'data/hk_data.csv' # 你期望输出的文件名
    
    try:
        convert_stock_data(input_filename, output_filename)
    except Exception as e:
        print(f"转换过程中出现错误: {e}")