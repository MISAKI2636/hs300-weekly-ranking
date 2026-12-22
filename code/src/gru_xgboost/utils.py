import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

# 导入配置
from config import FEATURES, TARGET_GRU, SEQ_LEN, VOL_WINDOW

class TimeSeriesDataset(Dataset):
    """PyTorch 时间序列数据集"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def preprocess_data(df, scaler=None, fit_scaler=True):
    """
    预处理数据：计算210日波动率，构建32日滑动窗口样本
    
    Parameters:
    -----------
    df : pd.DataFrame
        输入数据
    scaler : StandardScaler, optional
        外部传入的 scaler，如果为 None 则内部创建
    fit_scaler : bool
        是否在数据上拟合 scaler（训练集=True，测试集=False）
    
    Returns:
    --------
    X_list, y_gru_list, y_xgb_list, info_df, scaler
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    df['T+1_open'] = df.groupby('股票代码')['开盘'].shift(-1)
    df['T+5_open'] = df.groupby('股票代码')['开盘'].shift(-5)
    df['target_5d_return'] = (df['T+5_open'] - df['T+1_open']) / df['T+1_open']
    X_list, y_gru_list, y_xgb_list = [], [], []
    info_list = []
    
    if scaler is None:
        scaler = StandardScaler()
    
    # 先在所有股票上全局拟合 scaler（仅训练集），避免数据穿越
    if fit_scaler:
        all_features = df[FEATURES].values
        scaler.fit(all_features)
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) <= SEQ_LEN:
            continue
            
        # 提取 210 日的历史单日涨跌幅绝对值平均值 (波动率)
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 提取特征并使用全局 scaler 进行标准化（只 transform，不 fit）
        features_data = group[FEATURES].values
        scaled_features = scaler.transform(features_data)
        
        for i in range(len(group) - SEQ_LEN):
            # 前32天作为输入
            x_window = scaled_features[i : i + SEQ_LEN]
            # 第33天作为预测目标
            target_row = group.iloc[i + SEQ_LEN]
            
            y_gru = target_row[TARGET_GRU].values
            y_xgb = target_row['涨跌幅']
            
            X_list.append(x_window)
            y_gru_list.append(y_gru)
            y_xgb_list.append(y_xgb)
            
            # 保存第33天的基准信息（供阶段二使用）
            # 注意：features_data[i + SEQ_LEN] 与 target_row 同一天，保证特征与标签时间对齐
            info_list.append({
                '股票代码': stock_code,
                '日期': target_row['日期'],
                'volatility_210d': target_row['volatility_210d'],
                **dict(zip([f"orig_{f}" for f in FEATURES], features_data[i + SEQ_LEN]))
            })
            
    return np.array(X_list), np.array(y_gru_list), np.array(y_xgb_list), pd.DataFrame(info_list), scaler

def preprocess_test_data(df, scaler):
    """
    专门用于推理测试集的预处理：
    使用训练集拟合好的 scaler 进行 transform，避免训练/推理分布偏移。
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    X_list = []
    info_list = []
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) < SEQ_LEN:
            continue # 如果某只股票历史不足32天，只能舍弃
            
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 只取该股票最后 SEQ_LEN 天的数据
        latest_window = group.iloc[-SEQ_LEN:].copy()
        
        # 使用训练集 scaler 进行 transform（不 fit）
        features_data = latest_window[FEATURES].values
        scaled_features = scaler.transform(features_data)
        
        X_list.append(scaled_features)
        
        # 保存基准信息用于后续 XGBoost (取最后一天的日期、波动率和原始特征)
        last_row = latest_window.iloc[-1]
        info_list.append({
            '股票代码': stock_code,
            '日期': last_row['日期'],
            'volatility_210d': last_row['volatility_210d'],
            **dict(zip([f"orig_{f}" for f in FEATURES], features_data[-1]))
        })
            
    return np.array(X_list), pd.DataFrame(info_list)
