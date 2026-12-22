import pandas as pd
import numpy as np

def merge_northbound_data(train_csv_path, nb_csv_path, output_csv_path):
    print(">>> 开始读取原有训练集与北向资金数据...")
    
    # 1. 读取基础训练集
    train_df = pd.read_csv(train_csv_path)
    train_df['日期'] = pd.to_datetime(train_df['日期'])
    # 确保股票代码是 6 位字符串
    train_df['股票代码'] = train_df['股票代码'].astype(str).str.zfill(6)
    
    # 2. 读取北向资金数据 (假设用制表符或逗号分隔，这里使用 pd.read_csv 的引擎自动推断)
    try:
        nb_df = pd.read_csv(nb_csv_path, sep='\t') 
        if len(nb_df.columns) < 5:
            nb_df = pd.read_csv(nb_csv_path) # 兜底逗号分隔
    except Exception as e:
        print(f"读取北向数据失败: {e}")
        return
        
    nb_df['交易日期'] = pd.to_datetime(nb_df['交易日期'])
    
    # 3. 数据清洗：去除千分位逗号，并转换为浮点数
    cols_to_clean = ['成交额(亿元,CNY)', '成交额占比(%)']
    for col in cols_to_clean:
        if nb_df[col].dtype == 'object':
            nb_df[col] = nb_df[col].str.replace(',', '', regex=False).astype(float)
            
    # 4. 拆分沪股通与深股通，过滤掉无用的港股通（南向）
    print(">>> 正在拆分沪股通与深股通数据...")
    sh_nb = nb_df[nb_df['类型'] == '沪股通'][['交易日期', '成交额(亿元,CNY)', '成交额占比(%)']].copy()
    sh_nb.rename(columns={'成交额(亿元,CNY)': '北向成交额_沪', '成交额占比(%)': '北向占比_沪'}, inplace=True)
    
    sz_nb = nb_df[nb_df['类型'] == '深股通'][['交易日期', '成交额(亿元,CNY)', '成交额占比(%)']].copy()
    sz_nb.rename(columns={'成交额(亿元,CNY)': '北向成交额_深', '成交额占比(%)': '北向占比_深'}, inplace=True)

    # 5. 为训练集打上市场标签 (上海 6开头，深圳 0 或 3 开头)
    train_df['Market'] = train_df['股票代码'].apply(lambda x: 'SH' if str(x).startswith('6') else 'SZ')
    
    # 6. 分别进行 Merge
    print(">>> 正在将宏观数据映射到对应的微观个股...")
    # 处理沪市股票
    sh_stocks = train_df[train_df['Market'] == 'SH'].merge(sh_nb, left_on='日期', right_on='交易日期', how='left')
    sh_stocks['北向总成交额'] = sh_stocks['北向成交额_沪']
    sh_stocks['北向总占比'] = sh_stocks['北向占比_沪']
    sh_stocks.drop(columns=['北向成交额_沪', '北向占比_沪', '交易日期'], inplace=True)
    
    # 处理深市股票
    sz_stocks = train_df[train_df['Market'] == 'SZ'].merge(sz_nb, left_on='日期', right_on='交易日期', how='left')
    sz_stocks['北向总成交额'] = sz_stocks['北向成交额_深']
    sz_stocks['北向总占比'] = sz_stocks['北向占比_深']
    sz_stocks.drop(columns=['北向成交额_深', '北向占比_深', '交易日期'], inplace=True)
    
    # 合并回全市场，并严格排序（防止破坏时序模型输入）
    merged_df = pd.concat([sh_stocks, sz_stocks]).sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    merged_df.drop(columns=['Market'], inplace=True)
    
    # 7. 处理缺失值（完美解决你 5.08 - 5.15 的数据断层问题）
    #print(">>> 正在处理时间轴对齐与缺失数据填充 (ffill)...")
    # 按照股票代码分组，使用前值填充 (ffill) 填补缺失的那一周
    #merged_df['北向总成交额'] = merged_df.groupby('股票代码')['北向总成交额'].fillna(method='ffill')
    #merged_df['北向总占比'] = merged_df.groupby('股票代码')['北向总占比'].fillna(method='ffill')
    
    # 对于极早期可能依然为 NaN 的数据，填 0 兜底
    #merged_df['北向总成交额'] = merged_df['北向总成交额'].fillna(0)
    #merged_df['北向总占比'] = merged_df['北向总占比'].fillna(0)
    
    # 8. 保存输出
    merged_df.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
    print(f">>> 整合完成！已将包含北向特征的数据集保存至: {output_csv_path}")
    print(f">>> 新增特征列: ['北向总成交额', '北向总占比']")

if __name__ == "__main__":
    # 配置路径（根据你的实际目录调整）
    # 建议你拿上一轮生成的 train_expanded.csv 作为输入，在此基础上继续叠加特征
    TRAIN_INPUT = "./data/train_expanded_with_hk.csv"  
    NB_INPUT = "./data/northbound.csv"
    OUTPUT = "./data/train_expanded_with_both.csv"
    
    merge_northbound_data(TRAIN_INPUT, NB_INPUT, OUTPUT)