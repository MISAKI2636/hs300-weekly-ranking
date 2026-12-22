import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from scipy.stats.mstats import winsorize
from scipy.stats import rankdata

# 假设在 config.py 中我们将特征分为了两类：
# LSTM_FEATURES = ['涨跌幅', 'K_Entity', 'Vol_Ratio_20d', 'RSI_14', 'MACD_norm', '换手率', 'Price_Vol_Divergence']
# MACRO_FEATURES = ['北向总成交额', '北向总占比', 'HK_Return', 'HK_Turnover']
from config_rank import LSTM_FEATURES, MACRO_FEATURES, SEQ_LEN, VOL_WINDOW, RANK_GROUP_BY

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

def winsorize_and_rank_by_date(info_df, target_col='target_5d_return'):
    """横截面目标转换：为 XGBoost LTR 准备 0-1 排名标签"""
    info_df = info_df.sort_values('日期').reset_index(drop=True)
    original_values = info_df[target_col].values
    info_df[f'{target_col}_winsorized'] = winsorize(original_values, limits=[0.01, 0.01])
    
    def rank_by_date(group):
        if len(group) == 1:
            group['target_rank'] = 0.5
        else:
            ranks = rankdata(group[f'{target_col}_winsorized'], method='average')
            group['target_rank'] = (ranks - 1) / (len(ranks) - 1)
        return group
    
    return info_df.groupby('日期', group_keys=False).apply(rank_by_date)

def preprocess_data_lstm(df):
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    # 比赛核心目标:T+1 到 T+5 开盘收益率
    df['T+1_open'] = df.groupby('股票代码')['开盘'].shift(-1)
    df['T+5_open'] = df.groupby('股票代码')['开盘'].shift(-5)
    # 🔒 安全除法:防止T+1开盘价为0
    df['target_5d_return'] = (df['T+5_open'] - df['T+1_open']) / df['T+1_open'].replace(0, np.nan)
    
    X_lstm_list, y_lstm_list = [], []
    info_list = []
    
    # 🔒🔒🔒 【终极防御补丁】在StandardScaler前强制清除infinity 🔒🔒🔒
    # 这是最后一道防线,确保任何上游遗漏的inf都被拦截
    print(">>> [防御] 清理LSTM特征中的infinity和NaN...")
    df[LSTM_FEATURES] = df[LSTM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # LSTM 时序特征标准化
    scaler_lstm = StandardScaler()
    df[LSTM_FEATURES] = scaler_lstm.fit_transform(df[LSTM_FEATURES])
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) <= SEQ_LEN + 5:
            continue
            
        group['volatility_210d'] = group['涨跌幅'].abs().rolling(window=VOL_WINDOW, min_periods=1).mean()
        features_data = group[LSTM_FEATURES].values
        
        for i in range(len(group) - SEQ_LEN - 5):
            x_window = features_data[i : i + SEQ_LEN]
            target_row = group.iloc[i + SEQ_LEN]
            
            if pd.isna(target_row['target_5d_return']):
                continue
            
            # 缩放 LSTM 目标，防止回归任务梯度爆炸 (放大100倍变百分比)
            y_lstm = np.array([target_row['target_5d_return'] * 100]) 
            
            X_lstm_list.append(x_window)
            y_lstm_list.append(y_lstm)
            
            # 记录截面信息，将宏观特征（港股/北向）提取到此处
            base_info = {
                '股票代码': stock_code,
                '日期': target_row['日期'],
                'volatility_210d': target_row['volatility_210d'],
                'target_5d_return': target_row['target_5d_return']
            }
            # 记录截面当日的宏观特征
            for macro_feat in MACRO_FEATURES:
                base_info[f"macro_{macro_feat}"] = target_row[macro_feat]
                
            info_list.append(base_info)
            
    info_df = pd.DataFrame(info_list)
    info_df = winsorize_and_rank_by_date(info_df, target_col='target_5d_return')
    
    info_df = info_df.sort_values(RANK_GROUP_BY).reset_index(drop=True)
    group_sizes = info_df.groupby(RANK_GROUP_BY).size().values
    
    return np.array(X_lstm_list), np.array(y_lstm_list), info_df, group_sizes