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

def preprocess_data(df):
    """
    预处理数据：计算210日波动率，构建32日滑动窗口样本
    
    关键修正：
    1. y_xgb 改为预测 target_5d_return（T+5到T+1的开盘价收益率）
    2. GRU 目标改为预测收益率而非绝对值
    3. 只保留有效的5日收益率样本（需要至少5天后的数据）
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    # 计算 T+1 和 T+5 的开盘价
    df['T+1_open'] = df.groupby('股票代码')['开盘'].shift(-1)
    df['T+5_open'] = df.groupby('股票代码')['开盘'].shift(-5)
    
    # 计算正确的5日收益率目标：(T+5开盘 - T+1开盘) / T+1开盘
    df['target_5d_return'] = (df['T+5_open'] - df['T+1_open']) / df['T+1_open']
    
    X_list, y_gru_list, y_xgb_list = [], [], []
    info_list = []
    
    # 全局标准化器（跨股票共享，增强泛化能力）
    scaler = StandardScaler()
    all_features = df[FEATURES].values
    scaler.fit(all_features)
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        # 至少需要 SEQ_LEN + 5 天数据（32天历史 + 5天未来）
        if len(group) <= SEQ_LEN + 5:
            continue
            
        # 提取 210 日的历史单日涨跌幅绝对值平均值 (波动率)
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 提取特征并使用全局标准化
        features_data = group[FEATURES].values
        scaled_features = scaler.transform(features_data)
        
        # 只能使用前 len(group) - 5 天作为样本起点（确保有5天后的数据）
        for i in range(len(group) - SEQ_LEN - 5):
            # 前32天作为输入
            x_window = scaled_features[i : i + SEQ_LEN]
            # 第33天作为预测目标
            target_row = group.iloc[i + SEQ_LEN]
            
            # 检查 target_5d_return 是否有效
            if pd.isna(target_row['target_5d_return']):
                continue
            
            # GRU 预测未来收益率相关指标（改为预测收益率而非绝对值）
            y_gru = target_row[TARGET_GRU].values
            
            # XGBoost 最终目标：5日开盘收益率（关键修正！）
            y_xgb = target_row['target_5d_return']
            
            X_list.append(x_window)
            y_gru_list.append(y_gru)
            y_xgb_list.append(y_xgb)
            
            # 保存第33天的基准信息（供阶段二使用）
            info_list.append({
                '股票代码': stock_code,
                '日期': target_row['日期'],
                'volatility_210d': target_row['volatility_210d'],
                **dict(zip([f"orig_{f}" for f in FEATURES], features_data[i + SEQ_LEN - 1]))
            })
            
    return np.array(X_list), np.array(y_gru_list), np.array(y_xgb_list), pd.DataFrame(info_list)
def preprocess_test_data(df):
    """
    专门用于推理测试集的预处理：
    只提取每只股票最近的 32 天作为输入，不计算未来的 label (T+5)。
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    X_list = []
    info_list = []
    scaler = StandardScaler()
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) < SEQ_LEN:
            continue # 如果某只股票历史不足32天，只能舍弃
            
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 只取该股票最后 SEQ_LEN 天的数据
        latest_window = group.iloc[-SEQ_LEN:].copy()
        
        # 特征标准化
        features_data = latest_window[FEATURES].values
        scaled_features = scaler.fit_transform(features_data)
        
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