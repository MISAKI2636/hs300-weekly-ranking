import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from scipy.stats.mstats import winsorize
from scipy.stats import rankdata

# 导入 Rank 版本配置
from config_rank import FEATURES, TARGET_GRU, SEQ_LEN, VOL_WINDOW, RANK_GROUP_BY

class TimeSeriesDataset(Dataset):
    """PyTorch 时间序列数据集"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def winsorize_and_rank_by_date(info_df, target_col='target_5d_return', 
                                 lower_percentile=0.01, upper_percentile=0.99):
    """
    横截面标签处理：Winsorization + 百分位排名转换
    
    目的：
    1. 消除极端异常值的梯度干扰（Winsorize 在 1% 和 99% 分位数）
    2. 将绝对收益转换为横截面排名（0到1之间），让模型学习相对强弱
    
    参数：
        info_df: 包含目标标签和日期的 DataFrame
        target_col: 目标列名（默认 'target_5d_return'）
        lower_percentile: Winsorize 下界百分位（默认 1%）
        upper_percentile: Winsorize 上界百分位（默认 99%）
    
    返回：
        处理后的 info_df（新增 'target_rank' 列）
    """
    print(f"\n>>> [横截面转换] 开始处理目标标签 '{target_col}'...")
    
    # 确保按日期排序
    info_df = info_df.sort_values('日期').reset_index(drop=True)
    
    # 步骤1：Winsorization（截断极值）
    # 在全局层面进行 Winsorize，限制在 1% 和 99% 分位数之间
    original_values = info_df[target_col].values.copy()
    winsorized_values = winsorize(original_values, 
                                   limits=[lower_percentile, 1 - upper_percentile])
    info_df[f'{target_col}_winsorized'] = winsorized_values
    
    # 打印 Winsorize 的效果
    original_min, original_max = original_values.min(), original_values.max()
    winsorized_min, winsorized_max = winsorized_values.min(), winsorized_values.max()
    print(f"    原始范围: [{original_min:.4f}, {original_max:.4f}]")
    print(f"    截断后范围: [{winsorized_min:.4f}, {winsorized_max:.4f}]")
    
    # 步骤2：按日期进行横截面百分位排名
    # 使用 method='average' 处理相同值，返回 0 到 1 之间的排名
    def rank_by_date(group):
        """对同一天的所有股票进行排名，返回百分位得分（0到1）"""
        if len(group) == 1:
            # 如果某天只有一只股票，直接赋值 0.5
            group['target_rank'] = 0.5
        else:
            # rankdata 返回 1 到 N 的排名，需要归一化到 0-1
            ranks = rankdata(group[f'{target_col}_winsorized'], method='average')
            # 归一化：(rank - 1) / (N - 1)，确保范围在 [0, 1]
            group['target_rank'] = (ranks - 1) / (len(ranks) - 1)
        return group
    
    info_df = info_df.groupby('日期', group_keys=False).apply(rank_by_date)
    
    # 验证转换结果
    rank_min, rank_max = info_df['target_rank'].min(), info_df['target_rank'].max()
    rank_mean, rank_std = info_df['target_rank'].mean(), info_df['target_rank'].std()
    print(f"    横截面排名范围: [{rank_min:.4f}, {rank_max:.4f}]")
    print(f"    横截面排名统计: 均值={rank_mean:.4f}, 标准差={rank_std:.4f}")
    
    # 打印每日样本量分布
    daily_counts = info_df.groupby('日期').size()
    print(f"    每日样本量: 最小={daily_counts.min()}, 最大={daily_counts.max()}, 平均={daily_counts.mean():.1f}")
    
    return info_df

def preprocess_data_rank(df):
    """
    【Rank 版本】预处理数据：计算210日波动率，构建32日滑动窗口样本
    
    关键改进：
    1. 返回 group_info 用于 Learning-to-Rank（按日期分组）
    2. 保留原始收益率用于构建相对排名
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
            
            # GRU 预测未来收益率相关指标
            y_gru = target_row[TARGET_GRU].values
            
            # XGBoost 最终目标：5日开盘收益率
            y_xgb = target_row['target_5d_return']
            
            X_list.append(x_window)
            y_gru_list.append(y_gru)
            y_xgb_list.append(y_xgb)
            
            # 保存第33天的基准信息（供阶段二使用）
            info_list.append({
                '股票代码': stock_code,
                '日期': target_row['日期'],
                'volatility_210d': target_row['volatility_210d'],
                'target_5d_return': y_xgb,  # 保存原始收益率用于横截面转换
                **dict(zip([f"orig_{f}" for f in FEATURES], features_data[i + SEQ_LEN - 1]))
            })
    
    # ==========================================
    # 横截面转换与 Winsorization
    # ==========================================
    info_df = pd.DataFrame(info_list)
    
    # 对标签进行横截面转换：Winsorization + 百分位排名
    info_df = winsorize_and_rank_by_date(info_df, target_col='target_5d_return')
    
    # 用横截面排名替换原始收益率作为 XGBoost 的目标
    y_xgb_ranked = info_df['target_rank'].values
    
    # ==========================================
    # 【Rank 关键】生成 group 信息（按日期分组）
    # ==========================================
    # XGBoost Rank 需要知道哪些样本属于同一组（同一天）
    info_df = info_df.sort_values(RANK_GROUP_BY).reset_index(drop=True)
    group_sizes = info_df.groupby(RANK_GROUP_BY).size().values
    
    print(f"\n>>> [数据预处理 - Rank] 完成样本构建:")
    print(f"    总样本数: {len(X_list)}")
    print(f"    特征维度: {np.array(X_list).shape}")
    print(f"    GRU目标维度: {np.array(y_gru_list).shape}")
    print(f"    XGB目标（横截面排名）: {y_xgb_ranked.shape}, 范围=[{y_xgb_ranked.min():.4f}, {y_xgb_ranked.max():.4f}]")
    print(f"    Group 数量: {len(group_sizes)} 个日期组")
    print(f"    Group 大小: 最小={group_sizes.min()}, 最大={group_sizes.max()}, 平均={group_sizes.mean():.1f}")
            
    return np.array(X_list), np.array(y_gru_list), y_xgb_ranked, info_df, group_sizes

def preprocess_test_data(df):
    """
    专门用于推理测试集的预处理：
    只提取每只股票最近的 32 天作为输入，不计算未来的 label (T+5)。
    """
    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    
    X_list = []
    info_list = []
    scaler = StandardScaler()
    all_features = df[FEATURES].values
    scaler.fit(all_features)

    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) < SEQ_LEN:
            continue
            
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 只取该股票最后 SEQ_LEN 天的数据
        latest_window = group.iloc[-SEQ_LEN:].copy()
        
        # 特征标准化
        features_data = latest_window[FEATURES].values
        scaled_features = scaler.transform(features_data)
        
        X_list.append(scaled_features)
        
        # 保存基准信息用于后续 XGBoost
        last_row = latest_window.iloc[-1]
        info_list.append({
            '股票代码': stock_code,
            '日期': last_row['日期'],
            'volatility_210d': last_row['volatility_210d'],
            **dict(zip([f"orig_{f}" for f in FEATURES], features_data[-1]))
        })
            
    return np.array(X_list), pd.DataFrame(info_list)