import pandas as pd
import numpy as np
import os

def process_hk_wide_data(input_file, output_file):
    print(f"正在读取港股原始数据: {input_file} ...")
    
    # 1. 读取数据，不设置表头，以便手动解析前两行
    # 根据你的实际文件类型，如果是 excel 则改用 pd.read_excel(input_file, header=None)
    df_raw = pd.read_csv(input_file, header=None, low_memory=False)
    
    # 2. 定位所有股票的起始列
    # 图1中，第二行（索引为1）包含 '日期' 的列，就是每只股票数据的起始列
    date_col_indices = df_raw.columns[df_raw.iloc[1] == '日期'].tolist()
    
    print(f"检测到 {len(date_col_indices)} 只股票的数据区块。正在进行长表转换...")
    
    all_stocks_data = []
    
    # 3. 遍历每个股票的数据区块
    for i in range(len(date_col_indices)):
        start_idx = date_col_indices[i]
        # 确定当前区块的结束列（下一个 '日期' 列，或者是数据表的最后一列）
        end_idx = date_col_indices[i+1] if i + 1 < len(date_col_indices) else df_raw.shape[1]
        
        # 截取当前股票的区块
        chunk = df_raw.iloc[:, start_idx:end_idx].copy()
        
        # 剔除可能存在的全空列（如截图中的 M 列）
        chunk = chunk.dropna(how='all', axis=1)
        
        # 提取股票代码（位于第0行，第0列）
        stock_code = str(chunk.iloc[0, 0]).strip()
        
        # 将第1行（英文列名）设置为当前区块的列名
        chunk.columns = chunk.iloc[1].tolist()
        
        # 丢弃前两行（表头行），保留纯数据
        chunk = chunk.iloc[2:].copy()
        
        # 剔除所有数据都是 NaN 的空行
        chunk = chunk.dropna(how='all', axis=0)
        
        # 添加标准化的股票代码列
        chunk['股票代码'] = stock_code
        
        all_stocks_data.append(chunk)

    # 4. 将所有股票数据纵向合并
    final_df = pd.concat(all_stocks_data, ignore_index=True)
    
    # 5. 列名映射（将港股的英文特征映射为 A 股的中文特征规范）
    rename_dict = {
        '日期': '日期',
        'open': '开盘',
        'close': '收盘',
        'high': '最高',
        'low': '最低',
        'volume': '成交量',
        'amt': '成交额',
        'turn': '换手率',
        'pct_chg': '涨跌幅',
        # 'vwap': '均价', # 如果 A 股数据没有这个特征，可以不保留
        # 'chg': '涨跌额' 
    }
    
    # 只保留需要的列，并进行重命名
    cols_to_keep = ['股票代码'] + [col for col in rename_dict.keys() if col in final_df.columns]
    final_df = final_df[cols_to_keep]
    final_df = final_df.rename(columns=rename_dict)
    
    # 6. 数据类型清洗
    print("正在清理数据类型与日期格式...")
    final_df['日期'] = pd.to_datetime(final_df['日期'])
    
    # 将除了 '股票代码' 和 '日期' 之外的所有列转为浮点数
    numeric_cols = [col for col in final_df.columns if col not in ['股票代码', '日期']]
    for col in numeric_cols:
        # 去除可能存在的逗号等字符，并转为数字
        if final_df[col].dtype == 'object':
            final_df[col] = final_df[col].astype(str).str.replace(',', '').replace('######', np.nan)
        final_df[col] = pd.to_numeric(final_df[col], errors='coerce')
    
    # 按照股票代码和日期进行严格排序
    final_df = final_df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    # 7. 导出最终文件
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    final_df.to_csv(output_file, index=False)
    print(f"✅ 处理完成！已成功转换为 A 股长表格式，保存至: {output_file}")
    print(final_df.head())

if __name__ == "__main__":
    # 请在这里修改为你的实际文件路径
    INPUT_CSV = "./data/港股.csv"   # 你的原始港股数据
    OUTPUT_CSV = "./data/hk_formatted.csv" # 转换后的标准长表数据
    
    process_hk_wide_data(INPUT_CSV, OUTPUT_CSV)