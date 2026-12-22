import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import joblib
import os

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

def preprocess_data(df, is_train=True, scaler_path='./model/scaler.pkl'):
    """
    预处理数据：计算210日波动率，构建32日滑动窗口样本
    修复点：将标准化器 (StandardScaler) 改为全局拟合，避免分组计算导致的未来函数泄露。
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    X_list, y_gru_list, y_xgb_list = [], [], []
    info_list = []
    
    # 提前保留一份原始数据的拷贝，用于后面记录 'orig_' 特征
    original_features_df = df[['股票代码', '日期'] + FEATURES].copy()
    
    # 【关键修复】：全局标准化，避免未来函数
    scaler = StandardScaler()
    if is_train:
        # 训练模式：拟合数据，并保存 Scaler 供后续推理使用
        df[FEATURES] = scaler.fit_transform(df[FEATURES])
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
    else:
        # （可选扩展）如果是独立调用此函数进行验证，应加载已有 Scaler
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            df[FEATURES] = scaler.transform(df[FEATURES])
        else:
            print(">>> [警告] 找不到已保存的 Scaler，将使用当前数据进行拟合（不推荐）")
            df[FEATURES] = scaler.fit_transform(df[FEATURES])
            
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) <= SEQ_LEN:
            continue
            
        # 提取 210 日的历史单日涨跌幅绝对值平均值 (波动率)
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 获取标准化后的特征
        features_data_scaled = group[FEATURES].values
        
        # 获取原始特征用于 info 记录
        orig_group = original_features_df[original_features_df['股票代码'] == stock_code].reset_index(drop=True)
        features_data_orig = orig_group[FEATURES].values
        
        for i in range(len(group) - SEQ_LEN):
            # 前32天作为输入 (使用缩放后的特征)
            x_window = features_data_scaled[i : i + SEQ_LEN]
            
            # 第33天作为预测目标
            target_row = group.iloc[i + SEQ_LEN]
            
            y_gru = target_row[TARGET_GRU].values
            y_xgb = target_row['涨跌幅']
            
            X_list.append(x_window)
            y_gru_list.append(y_gru)
            y_xgb_list.append(y_xgb)
            
            # 保存第33天的基准信息（供阶段二使用）
            info_list.append({
                '股票代码': stock_code,
                '日期': target_row['日期'],
                'volatility_210d': target_row['volatility_210d'],
                **dict(zip([f"orig_{f}" for f in FEATURES], features_data_orig[i + SEQ_LEN - 1]))
            })
            
    return np.array(X_list), np.array(y_gru_list), np.array(y_xgb_list), pd.DataFrame(info_list)


def preprocess_test_data(df, scaler_path='./model/scaler.pkl'):
    """
    专门用于推理测试集的预处理：
    只提取每只股票最近的 32 天作为输入，不计算未来的 label (T+5)。
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    X_list = []
    info_list = []
    
    # 提前保留原始特征用于 info 记录
    original_features_df = df[['股票代码', '日期'] + FEATURES].copy()
    
    # 【关键修复】：必须加载训练集保存的 Scaler！绝对不能在这里重新 fit
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        df[FEATURES] = scaler.transform(df[FEATURES])
    else:
        raise FileNotFoundError(f">>> [错误] 找不到模型缩放器 {scaler_path}，请先运行训练脚本！")
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) < SEQ_LEN:
            continue # 如果某只股票历史不足 32 天，只能舍弃
            
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 只取该股票最后 SEQ_LEN 天的数据
        latest_window = group.iloc[-SEQ_LEN:].copy()
        
        # 获取标准化后的特征片段
        features_data_scaled = latest_window[FEATURES].values
        X_list.append(features_data_scaled)
        
        # 保存基准信息用于后续 XGBoost (取最后一天的日期、波动率和原始特征)
        last_row = latest_window.iloc[-1]
        orig_last_row = original_features_df[(original_features_df['股票代码'] == stock_code)].iloc[-1]
        
        info_list.append({
            '股票代码': stock_code,
            '日期': last_row['日期'],
            'volatility_210d': last_row['volatility_210d'],
            **dict(zip([f"orig_{f}" for f in FEATURES], orig_last_row[FEATURES].values))
        })
            
    return np.array(X_list), pd.DataFrame(info_list)