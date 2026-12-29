import pandas as pd

def format_wide_hk_excel(raw_excel_path, formatted_csv_path):
    print(">>> 开始解析宽表格式的港股 Excel 数据...")
    
    # 1. 读取整个Excel (不预设表头)
    df = pd.read_excel(raw_excel_path, header=None, engine='openpyxl')
    
    # 2. 提取并清理表头信息
    # 第一行 (索引0)，从第二列开始是股票代码，向前填充合并单元格
    tickers = df.iloc[0, 1:].ffill().astype(str)
    tickers = tickers.str.replace('.HK', '', regex=False)
    
    # 第二行 (索引1)，从第二列开始是特征名称
    features = df.iloc[1, 1:].astype(str)
    
    # 3. 提取纯数据部分 (第三行及之后)
    df_data = df.iloc[2:].copy()
    
    # 【核心修复】：先将第一列设置为行索引，并命名为 '日期'
    df_data.set_index(df_data.columns[0], inplace=True)
    df_data.index.name = '日期'
    
    # 4. 构建纯粹的标准 MultiIndex 列名
    multi_cols = pd.MultiIndex.from_arrays([tickers, features], names=['股票代码', '特征'])
    df_data.columns = multi_cols
    
    # 5. 数据重塑 (Wide to Long)
    # 此时按 '股票代码' 降维，reset_index 后必定会生成名为 '股票代码' 的列
    df_long = df_data.stack(level=0).reset_index()
    
    # 6. 数据清洗与格式化
    # 规范化日期格式
    df_long['日期'] = pd.to_datetime(df_long['日期']).dt.strftime('%Y-%m-%d')
    
    # 规范化股票代码 (补齐5位字符串)
    df_long['股票代码'] = df_long['股票代码'].str.split('.').str[0].str.zfill(5)
    
    # 统一列名以对齐 merge_hk_data.py
    rename_dict = {
        '收盘价': '收盘',
        '开盘价': '开盘',
        '最高价': '最高',
        '最低价': '最低'
    }
    df_long = df_long.rename(columns=rename_dict)
    
    # 确保合并所需的列都在
    required_cols = ['日期', '股票代码', '收盘', '涨跌幅', '换手率']
    for col in required_cols:
        if col not in df_long.columns:
            print(f"警告：未找到 {col} 列，将填充 0")
            df_long[col] = 0
            
    # 提取需要的列并按时间序列排序
    df_clean = df_long[required_cols].copy()
    df_clean = df_clean.sort_values(['股票代码', '日期']).reset_index(drop=True)
    
    # 7. 保存为标准 CSV，供后续融合脚本调用
    df_clean.to_csv(formatted_csv_path, index=False, encoding='utf-8-sig')
    
    print(">>> 数据重塑完成！")
    print(f">>> 转换后的前5行数据示例:\n{df_clean.head()}")
    print(f">>> 标准化港股数据已保存至: {formatted_csv_path}")

if __name__ == "__main__":
    # 根据你的终端报错信息，这里换成你实际的路径
    RAW_EXCEL_INPUT = "data/22号港股.xlsx"  
    FORMATTED_OUTPUT = "data/hk_data.csv"  
    
    format_wide_hk_excel(RAW_EXCEL_INPUT, FORMATTED_OUTPUT)