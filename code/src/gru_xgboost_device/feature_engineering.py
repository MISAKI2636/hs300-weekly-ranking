import pandas as pd
import numpy as np

def add_technical_indicators(df):
    """
    对股票数据进行特征工程（精简版）
    
    核心改进：
    1. 只保留10个核心特征，避免维度灾难
    2. 移除短期噪声特征（K线形态、VWAP等）
    3. 保留对5日收益预测最有价值的特征
    4. 严格避免未来函数（不使用bfill）
    """
    # 确保按照股票代码和日期排序
    df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
    
    def calculate_features(group):
        """
        分组计算技术指标（消除绝对数值的平稳化版本）
        """
        # 1. 乖离率 Bias（替代绝对 MA5 和 MA20）
        # 先计算均线作为中间变量
        ma5 = group['收盘'].rolling(window=5, min_periods=1).mean()
        ma20 = group['收盘'].rolling(window=20, min_periods=1).mean()
        
        # 计算乖离率：(收盘价 - 均线) / 均线 (加 1e-8 防止除以 0)
        group['Bias_5d'] = (group['收盘'] - ma5) / (ma5 + 1e-8)
        group['Bias_20d'] = (group['收盘'] - ma20) / (ma20 + 1e-8)
        
        # 2. 量比 Volume Ratio（替代绝对成交量）
        # 计算过去20天平均成交量
        vol_ma20 = group['成交量'].rolling(window=20, min_periods=1).mean()
        # 计算量比：今日成交量 / 20日均量
        group['Vol_Ratio_20d'] = group['成交量'] / (vol_ma20 + 1e-8)
        
        # 3. K线实体比例（替代绝对的开盘价和收盘价）
        # 实体大小 = (收盘 - 开盘) / 开盘
        group['K_Entity'] = (group['收盘'] - group['开盘']) / (group['开盘'] + 1e-8)
        
        # 4. 价格动量（保留）
        group['Return_5d'] = group['收盘'].pct_change(5).fillna(0)
        
        # 5. RSI指标（保留）
        delta = group['收盘'].diff()
        gain = delta.where(delta > 0, 0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / (loss + 1e-8)
        group['RSI_14'] = 100 - (100 / (1 + rs))
        
        # 6. 真实波动率（修正：用收益率算标准差，而不是用绝对价格算）
        group['Vol_20d_pct'] = group['涨跌幅'].rolling(window=20, min_periods=1).std().fillna(0)
        
        # 7. 归一化 MACD（修正：让 MACD 除以收盘价，消除高低价股的量纲差异）
        exp1 = group['收盘'].ewm(span=12, adjust=False).mean()
        exp2 = group['收盘'].ewm(span=26, adjust=False).mean()
        macd_raw = exp1 - exp2
        group['MACD_norm'] = macd_raw / (group['收盘'] + 1e-8)
        
        return group
    
    print("正在进行特征工程（精简版）...")
    print("生成技术特征: Bias_5d, Bias_20d, Vol_Ratio_20d, K_Entity, Return_5d, RSI_14, Vol_20d_pct, MACD_norm")
    
    # 应用分组计算
    df_expanded = df.groupby('股票代码', group_keys=True).apply(calculate_features).reset_index(drop=True)
    
    # 【关键】用0填充NaN，绝对不使用bfill避免未来函数
    df_expanded = df_expanded.fillna(0)
    
    # 验证特征列是否存在
    required_features = [
        '涨跌幅', 'K_Entity', 'Vol_Ratio_20d', 'Bias_5d', 'Bias_20d', 
        'Return_5d', 'RSI_14', 'Vol_20d_pct', 'MACD_norm', '换手率'
    ]
    
    missing_features = [f for f in required_features if f not in df_expanded.columns]
    if missing_features:
        raise ValueError(f"缺少以下特征列: {missing_features}")
    
    print("特征工程完成！")
    
    return df_expanded

def analyze_feature_importance(df, target_col='涨跌幅', top_k=10):
    """
    分析特征重要性（可选工具函数）
    
    使用互信息评估特征与目标的关联程度
    """
    from sklearn.feature_selection import mutual_info_regression
    
    feature_cols = [
        '开盘', '收盘', '成交量', '涨跌幅',
        'MA5_Close', 'MA20_Close', 'Return_5d', 'RSI_14', 'Vol_20d', 'MACD'
    ]

    # 确保所有特征都存在
    available_features = [f for f in feature_cols if f in df.columns]
    
    if target_col not in df.columns:
        print(f"目标列 {target_col} 不存在，跳过特征重要性分析")
        return
    
    # 提取特征和目标
    X = df[available_features].fillna(0).values
    y = df[target_col].fillna(0).values
    
    # 计算互信息
    mi_scores = mutual_info_regression(X, y, random_state=42)
    
    # 创建特征重要性DataFrame
    importance_df = pd.DataFrame({
        'feature': available_features,
        'mi_score': mi_scores
    }).sort_values('mi_score', ascending=False)
    
    print("\n特征重要性排序（互信息）:")
    print(importance_df.head(top_k))
    
    return importance_df

if __name__ == "__main__":
    # 处理训练集
    print("=" * 80)
    print("处理训练集数据...")
    print("=" * 80)
    train_df = pd.read_csv('./data/train.csv')
    train_df = add_technical_indicators(train_df)
    train_df.to_csv('./data/train_expanded.csv', index=False, encoding='utf-8-sig')
    print(f"训练集保存至: ./data/train_expanded.csv")
    
    print("\n" + "=" * 80)
    print("数据特征工程完成！")
    print("=" * 80)
    