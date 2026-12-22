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
        
        # 计算乖离率：(收盘价 - 均线) / 均线 (🔒安全除法：0值转NaN)
        group['Bias_5d'] = (group['收盘'] - ma5) / ma5.replace(0, np.nan)
        group['Bias_20d'] = (group['收盘'] - ma20) / ma20.replace(0, np.nan)
        
        # 2. 量比 Volume Ratio（替代绝对成交量）
        # 计算过去20天平均成交量
        vol_ma20 = group['成交量'].rolling(window=20, min_periods=1).mean()
        # 计算量比：今日成交量 / 20日均量 (🔒安全除法：0值转NaN)
        group['Vol_Ratio_20d'] = group['成交量'] / vol_ma20.replace(0, np.nan)
        
        # 3. K线实体比例（替代绝对的开盘价和收盘价）
        # 实体大小 = (收盘 - 开盘) / 开盘 (🔒安全除法：0值转NaN)
        group['K_Entity'] = (group['收盘'] - group['开盘']) / group['开盘'].replace(0, np.nan)
        
        # 4. 价格动量（保留）(🔒安全除法：避免pct_change产生inf)
        group['Return_5d'] = ((group['收盘'] - group['收盘'].shift(5)) / group['收盘'].shift(5).replace(0, np.nan)).fillna(0)
        
        # 5. RSI指标（保留）(🔒安全除法：0值转NaN)
        delta = group['收盘'].diff()
        gain = delta.where(delta > 0, 0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        group['RSI_14'] = 100 - (100 / (1 + rs))
        
        # 6. 真实波动率（修正：用收益率算标准差，而不是用绝对价格算）
        group['Vol_20d_pct'] = group['涨跌幅'].rolling(window=20, min_periods=1).std().fillna(0)
        
        # 7. 归一化 MACD（修正：让 MACD 除以收盘价，消除高低价股的量纲差异）(🔒安全除法：0值转NaN)
        exp1 = group['收盘'].ewm(span=12, adjust=False).mean()
        exp2 = group['收盘'].ewm(span=26, adjust=False).mean()
        macd_raw = exp1 - exp2
        group['MACD_norm'] = macd_raw / group['收盘'].replace(0, np.nan)
        
        # ========== V4 高级特征：5个高价值因子 ==========
        
        # 8. Price_Vol_Divergence（价量背离指标）
        # 价格动量 vs 成交量动量的差异，捕捉价量背离信号
        price_momentum = group['收盘'].pct_change(5)
        vol_momentum = group['成交量'].pct_change(5)
        # 🔒 安全处理：先replace inf，再fillna
        group['Price_Vol_Divergence'] = (price_momentum - vol_momentum).replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # 9. BB_Squeeze（布林带收缩指标）
        # 布林带宽度 = (上轨 - 下轨) / 中轨，越小代表波动率越低，可能面临突破
        rolling_mean = group['收盘'].rolling(window=20, min_periods=1).mean()
        rolling_std = group['收盘'].rolling(window=20, min_periods=1).std()
        upper_band = rolling_mean + 2 * rolling_std
        lower_band = rolling_mean - 2 * rolling_std
        # 🔒 安全除法
        group['BB_Squeeze'] = ((upper_band - lower_band) / rolling_mean.replace(0, np.nan)).fillna(0)
        
        # 10. MFI_14（资金流量指标，Money Flow Index）
        # 结合价格和成交量的RSI，衡量资金进出强度
        typical_price = (group['最高'] + group['最低'] + group['收盘']) / 3
        raw_money_flow = typical_price * group['成交量']
        
        # 计算正负资金流
        price_change = typical_price.diff()
        positive_flow = raw_money_flow.where(price_change > 0, 0).rolling(window=14, min_periods=1).sum()
        negative_flow = raw_money_flow.where(price_change < 0, 0).rolling(window=14, min_periods=1).sum()
        
        # 🔒 安全除法：计算MFI
        money_ratio = positive_flow / negative_flow.replace(0, np.nan)
        group['MFI_14'] = (100 - (100 / (1 + money_ratio))).fillna(50)  # 默认50表示中性
        
        # 11. Vol_Skew（成交量偏度）
        # 近期成交量分布的偏度，正偏表示放量，负偏表示缩量
        group['Vol_Skew'] = group['成交量'].rolling(window=20, min_periods=3).skew().fillna(0)
        
        # 12. Momentum_Accel（动量加速度）
        # 5日动量的变化率，衡量趋势强化或衰减
        momentum_5d = group['收盘'].pct_change(5)
        # 动量的动量 = 动量变化率
        group['Momentum_Accel'] = momentum_5d.diff().replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return group
    
    print("正在进行特征工程（V4完整版）...")
    print("基础特征(10个): 涨跌幅, K_Entity, Vol_Ratio_20d, Bias_5d, Bias_20d, Return_5d, RSI_14, Vol_20d_pct, MACD_norm, 换手率")
    print("高级特征(5个): Price_Vol_Divergence, BB_Squeeze, MFI_14, Vol_Skew, Momentum_Accel")
    
    # 应用分组计算
    df_expanded = df.groupby('股票代码', group_keys=True).apply(calculate_features).reset_index(drop=True)
    
    # 【关键】多层清洗：先清除inf，再填充NaN
    print(">>> [安全防御] 清理所有 infinity 和 NaN 值...")
    # 第一层：清除 infinity
    df_expanded = df_expanded.replace([np.inf, -np.inf], np.nan)
    # 第二层：用0填充NaN（绝对不使用bfill避免未来函数）
    df_expanded = df_expanded.fillna(0)
    
    # 验证特征列是否存在（V4完整版：15个特征）
    required_features = [
        '涨跌幅', 'K_Entity', 'Vol_Ratio_20d', 'Bias_5d', 'Bias_20d', 
        'Return_5d', 'RSI_14', 'Vol_20d_pct', 'MACD_norm', '换手率',
        'Price_Vol_Divergence', 'BB_Squeeze', 'MFI_14', 'Vol_Skew', 'Momentum_Accel'
    ]
    
    missing_features = [f for f in required_features if f not in df_expanded.columns]
    if missing_features:
        raise ValueError(f"缺少以下特征列: {missing_features}")
    
    print(f"特征工程完成！生成 {len(required_features)} 个特征")
    
    return df_expanded

def analyze_feature_importance(df, target_col='涨跌幅', top_k=15):
    """
    分析特征重要性（可选工具函数）
    
    使用互信息评估特征与目标的关联程度
    """
    from sklearn.feature_selection import mutual_info_regression
    
    # V4完整特征列表
    feature_cols = [
        '涨跌幅', 'K_Entity', 'Vol_Ratio_20d', 'Bias_5d', 'Bias_20d', 
        'Return_5d', 'RSI_14', 'Vol_20d_pct', 'MACD_norm', '换手率',
        'Price_Vol_Divergence', 'BB_Squeeze', 'MFI_14', 'Vol_Skew', 'Momentum_Accel'
    ]
    
    # 确保所有特征都存在
    available_features = [f for f in feature_cols if f in df.columns]
    
    if target_col not in df.columns:
        print(f"目标列 {target_col} 不存在，跳过特征重要性分析")
        return
    
    # 🔒 安全提取：清除infinity和NaN
    print(">>> [安全防御] 清理特征数据中的 infinity 和 NaN...")
    X = df[available_features].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y = df[target_col].replace([np.inf, -np.inf], np.nan).fillna(0).values
    
    # 再次验证是否还有无效值
    if np.any(np.isinf(X)) or np.any(np.isnan(X)):
        print("⚠️  警告：特征数据仍包含无效值，跳过分析")
        return None
    
    # 计算互信息
    mi_scores = mutual_info_regression(X, y, random_state=42)
    
    # 创建特征重要性DataFrame
    importance_df = pd.DataFrame({
        'feature': available_features,
        'mi_score': mi_scores
    }).sort_values('mi_score', ascending=False)
    
    print("\n✅ 特征重要性排序（互信息）:")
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
    
    # 处理测试集
    print("\n" + "=" * 80)
    print("处理测试集数据...")
    print("=" * 80)
    test_df = pd.read_csv('./data/test.csv')
    test_df = add_technical_indicators(test_df)
    test_df.to_csv('./data/test_expanded.csv', index=False, encoding='utf-8-sig')
    print(f"测试集保存至: ./data/test_expanded.csv")
    
    print("\n" + "=" * 80)
    print("数据特征工程完成！")
    print("=" * 80)
    
    # 可选：分析特征重要性
    try:
        print("\n分析训练集特征重要性...")
        analyze_feature_importance(train_df, target_col='涨跌幅')
    except Exception as e:
        print(f"特征重要性分析失败: {e}")