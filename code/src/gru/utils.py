import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import joblib
import os

# 导入配置
from config import FEATURES, SEQ_LEN, VOL_WINDOW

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
    预处理数据：构建正确的T+1到T+5开盘价收益率标签
    
    核心修复：
    1. Label改为forward return: (open_t5 - open_t1) / open_t1
    2. 全局标准化，避免未来函数泄露
    3. 需要至少 SEQ_LEN + 5 天的数据
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    X_list, y_list = [], []
    info_list = []
    
    # 保留原始特征用于后续分析（特别是开盘价）
    cols = list(dict.fromkeys(['股票代码', '日期', '开盘'] + FEATURES))
    original_features_df = df[cols].copy()
    
    # 【关键修复】全局标准化
    scaler = StandardScaler()
    if is_train:
        df[FEATURES] = scaler.fit_transform(df[FEATURES])
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        print(f">>> [INFO] 已保存StandardScaler到 {scaler_path}")
    else:
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            df[FEATURES] = scaler.transform(df[FEATURES])
            print(f">>> [INFO] 已加载StandardScaler: {scaler_path}")
        else:
            raise FileNotFoundError(f">>> [ERROR] 找不到Scaler: {scaler_path}")
            
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        
        # 【关键修复】需要至少 SEQ_LEN + 5 天的数据
        if len(group) < SEQ_LEN + 5:
            continue
            
        # 计算210日波动率
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 获取标准化后的特征
        features_data_scaled = group[FEATURES].values
        
        # 获取原始特征（用于提取开盘价）
        orig_group = original_features_df[original_features_df['股票代码'] == stock_code].reset_index(drop=True)
        
        # 【核心修复】构建正确的forward return标签
        for i in range(len(group) - SEQ_LEN - 4):  # 注意：-4是因为需要T+5，索引从0开始
            # 前SEQ_LEN天作为输入序列
            x_window = features_data_scaled[i : i + SEQ_LEN]
            
            # 获取T+1和T+5的开盘价
            idx_t1 = i + SEQ_LEN      # T+1日索引
            idx_t5 = i + SEQ_LEN + 4  # T+5日索引
            
            open_t1 = float(orig_group.at[idx_t1,'开盘'])
            open_t5 = float(orig_group.at[idx_t5,'开盘'])
            
            # 计算5日收益率 (这才是比赛要求的目标)
            if open_t1 > 0:
                forward_return = (open_t5 - open_t1) / open_t1
            else:
                forward_return = 0.0  # 异常情况处理
            
            X_list.append(x_window)
            y_list.append(forward_return)
            
            # 保存元信息（用于后续分析和组合构建）
            target_row = group.iloc[idx_t1]
            info_list.append({
                '股票代码': stock_code,
                '日期': target_row['日期'],
                'volatility_210d': target_row['volatility_210d'],
                'open_t1': open_t1,
                'open_t5': open_t5,
                **dict(zip([f"orig_{f}" for f in FEATURES], orig_group.iloc[idx_t1][FEATURES].values))
            })
    
    print(f">>> [INFO] 预处理完成：生成 {len(X_list)} 个训练样本")
    return np.array(X_list), np.array(y_list), pd.DataFrame(info_list)


def preprocess_test_data(df, scaler_path='./model/scaler.pkl'):
    """
    专门用于推理测试集的预处理
    
    核心逻辑：
    1. 只提取每只股票最近的SEQ_LEN天作为输入
    2. 不计算未来标签（因为是预测阶段）
    3. 必须使用训练集保存的Scaler
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    X_list = []
    info_list = []
    
    cols = list(dict.fromkeys(['股票代码', '日期', '开盘'] + FEATURES))
    original_features_df = df[cols].copy()
    
    # 【关键】必须加载训练集的Scaler
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f">>> [ERROR] 找不到Scaler: {scaler_path}")
    
    scaler = joblib.load(scaler_path)
    df[FEATURES] = scaler.transform(df[FEATURES])
    print(f">>> [INFO] 已加载StandardScaler: {scaler_path}")
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        
        if len(group) < SEQ_LEN:
            print(f">>> [WARNING] 股票 {stock_code} 历史数据不足{SEQ_LEN}天，跳过")
            continue
            
        # 计算波动率
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 只取最后SEQ_LEN天
        latest_window = group.iloc[-SEQ_LEN:].copy()
        features_data_scaled = latest_window[FEATURES].values
        X_list.append(features_data_scaled)
        
        # 保存最后一天的元信息
        last_row = latest_window.iloc[-1]
        orig_last_row = original_features_df[original_features_df['股票代码'] == stock_code].iloc[-1]
        
        info_list.append({
            '股票代码': stock_code,
            '日期': last_row['日期'],
            'volatility_210d': last_row['volatility_210d'],
            'last_open': orig_last_row['开盘'],  # 记录最后一天的开盘价
            **dict(zip([f"orig_{f}" for f in FEATURES], orig_last_row[FEATURES].values))
        })
    
    print(f">>> [INFO] 测试集预处理完成：生成 {len(X_list)} 个股票的预测样本")
    return np.array(X_list), pd.DataFrame(info_list)


def generate_portfolio(predictions_df, max_stocks=5, cash_buffer=0.05, min_return=0.0):
    """
    生成投资组合：考虑风险调整后的收益
    
    参数：
        predictions_df: 包含预测结果的DataFrame，必须有列：股票代码, pred_return, volatility_210d
        max_stocks: 最多选择的股票数量
        cash_buffer: 现金缓冲比例
        min_return: 最小预期收益阈值
    
    返回：
        result_df: 包含 stock_id 和 weight 的DataFrame
    """
    # 只选择正预期收益的股票
    positive_df = predictions_df[predictions_df['pred_return'] > min_return].copy()
    
    if len(positive_df) == 0:
        print(">>> [WARNING] 没有正预期收益的股票，返回空组合（全部持现金）")
        return pd.DataFrame({'stock_id': [], 'weight': []})
    
    # 计算风险调整收益（简化版Sharpe比率）
    positive_df['risk_adj_return'] = (
        positive_df['pred_return'] / (positive_df['volatility_210d'] + 0.001)
    )
    
    # 按风险调整收益排序，取前max_stocks只
    top_stocks = positive_df.nlargest(max_stocks, 'risk_adj_return')
    
    # 权重分配：与风险调整收益成正比
    weight_sum = top_stocks['risk_adj_return'].sum()
    if weight_sum > 0:
        top_stocks['weight'] = top_stocks['risk_adj_return'] / weight_sum
    else:
        # 兜底策略：平均分配
        top_stocks['weight'] = 1.0 / len(top_stocks)
    
    # 应用现金缓冲
    top_stocks['weight'] = top_stocks['weight'] * (1 - cash_buffer)
    
    # 确保权重和不超过1
    total_weight = top_stocks['weight'].sum()
    if total_weight > 1.0:
        top_stocks['weight'] = top_stocks['weight'] / total_weight * (1 - cash_buffer)
    
    # 格式化输出
    result_df = pd.DataFrame({
        'stock_id': top_stocks['股票代码'].apply(lambda x: f"{int(x):06d}"),
        'weight': top_stocks['weight'].round(4)
    })
    
    print(f"\n>>> 组合总权重: {result_df['weight'].sum():.4f}")
    print(f">>> 现金持仓: {1 - result_df['weight'].sum():.4f}")
    
    return result_df