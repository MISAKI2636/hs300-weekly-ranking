import pandas as pd
import numpy as np
import os

def merge_hk_features(train_csv, hk_csv, output_csv):
    print(">>> 开始融合港股特征...")
    
    # 1. 读取基础训练集 (包含了基础技术指标和北向资金)
    train_df = pd.read_csv(train_csv)
    train_df['日期'] = pd.to_datetime(train_df['日期'])
    train_df['股票代码'] = train_df['股票代码'].astype(str).str.zfill(6)
    
    # 2. 读取港股数据
    hk_df = pd.read_csv(hk_csv)
    hk_df['日期'] = pd.to_datetime(hk_df['日期'])
    # 假设你的港股代码清理后是字符串格式
    hk_df['股票代码'] = hk_df['股票代码'].astype(str)
    
    # 提取需要的港股特征，并重命名防止冲突
    hk_features = hk_df[['日期', '股票代码', '收盘', '涨跌幅', '换手率']].copy()
    hk_features.rename(columns={
        '股票代码': 'HK_Code',
        '收盘': 'HK_Close',
        '涨跌幅': 'HK_Return',
        '换手率': 'HK_Turnover'
    }, inplace=True)
    
    # 3. 构建 A-H 股映射字典 (需要你根据沪深300成分股手动完善)
    # 示例格式：A股代码 -> H股代码
    ah_mapping = {
        '601318': '02318', # 中国平安
        '600036': '03968', # 招商银行
        '002594': '01211', # 比亚迪
        # ... 补充其他包含 H 股的沪深300股票
    }
    
    # 为训练集添加对应的 H股代码 列
    train_df['HK_Code'] = train_df['股票代码'].map(ah_mapping)
    
    # 4. 合并 A 股与对应的 H 股数据
    print(">>> 正在对齐 A-H 股时间序列...")
    merged_df = pd.merge(train_df, hk_features, 
                         left_on=['日期', 'HK_Code'], 
                         right_on=['日期', 'HK_Code'], 
                         how='left')
    
    # 5. 特征工程：计算 AH 相关性指标 (🔒安全除法：0值转NaN)
    # 注意：这里未乘汇率，仅计算相对偏离度，配合后续的 StandardScaler 足够模型学习
    merged_df['AH_Price_Ratio'] = merged_df['收盘'] / merged_df['HK_Close'].replace(0, np.nan)
    
    # 6. 处理非 A+H 股的缺失值 (统计学上的填补策略)
    # 对于没有 H 股的标的，填充 0（表示没有溢价或港股动量）
    # 或者用当天所有 H 股涨跌幅的均值（即恒生代理）来填补 'HK_Return'
    print(">>> 处理非 A+H 股缺失值...")
    daily_hk_mean_return = merged_df.groupby('日期')['HK_Return'].transform('mean')
    
    merged_df['HK_Return'] = merged_df['HK_Return'].fillna(daily_hk_mean_return).fillna(0)
    merged_df['HK_Turnover'] = merged_df['HK_Turnover'].fillna(0)
    merged_df['AH_Price_Ratio'] = merged_df['AH_Price_Ratio'].fillna(0) 
    
    # 清理中间列
    merged_df.drop(columns=['HK_Code', 'HK_Close'], inplace=True)
    
    # 排序与保存
    merged_df = merged_df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    merged_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    print(f">>> 整合完成！新增特征: ['HK_Return', 'HK_Turnover', 'AH_Price_Ratio']")
    print(f">>> 保存至: {output_csv}")

if __name__ == "__main__":
    TRAIN_INPUT = "./data/train_expanded_with_nb.csv"  
    HK_INPUT = "./data/hk_data.csv"
    OUTPUT = "./data/train_expanded_with_hk.csv"
    merge_hk_features(TRAIN_INPUT, HK_INPUT, OUTPUT)