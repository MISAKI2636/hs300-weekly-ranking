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
        分组计算技术指标
        
        保留的10个核心特征：
        1. 开盘 - 基础价格
        2. 收盘 - 基础价格
        3. 成交量 - 流动性指标
        4. 涨跌幅 - 动量指标
        5. MA5_Close - 短期趋势
        6. MA20_Close - 中期趋势
        7. Return_5d - 5日动量
        8. RSI_14 - 超买超卖指标
        9. Vol_20d - 波动率
        10. MACD - 趋势强度
        """
        
        # 1. 移动平均线（只保留MA5和MA20，移除MA10）
        group['MA5_Close'] = group['收盘'].rolling(window=5, min_periods=1).mean()
        group['MA20_Close'] = group['收盘'].rolling(window=20, min_periods=1).mean()
        
        # 2. 价格动量（只保留5日动量，移除1日动量）
        group['Return_5d'] = group['收盘'].pct_change(5).fillna(0)
        
        # 3. RSI指标（14天）
        delta = group['收盘'].diff()
        gain = delta.where(delta > 0, 0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / (loss + 1e-8)
        group['RSI_14'] = 100 - (100 / (1 + rs))
        
        # 4. 波动率（20天滚动标准差）
        group['Vol_20d'] = group['收盘'].rolling(window=20, min_periods=1).std().fillna(0)
        
        # 5. MACD（只保留MACD值，移除Signal和Hist）
        exp1 = group['收盘'].ewm(span=12, adjust=False).mean()
        exp2 = group['收盘'].ewm(span=26, adjust=False).mean()
        group['MACD'] = exp1 - exp2
        
        # 移除以下噪声特征：
        # - MA10_Close（与MA5和MA20冗余）
        # - MA5_Volume（成交量均线对5日预测作用不大）
        # - Return_1d（短期噪声）
        # - MACD_Signal, MACD_Hist（MACD衍生指标，冗余）
        # - K_Body, Upper_Shadow, Lower_Shadow（K线形态，短期噪声）
        # - VWAP_Change（短期噪声）
        
        return group
    
    print("正在进行特征工程（精简版）...")
    print("保留的10个核心特征: 开盘, 收盘, 成交量, 涨跌幅, MA5_Close, MA20_Close, Return_5d, RSI_14, Vol_20d, MACD")
    
    # 应用分组计算
    df_expanded = df.groupby('股票代码', group_keys=True).apply(calculate_features).reset_index(drop=True)
    
    # 【关键】用0填充NaN，绝对不使用bfill避免未来函数
    df_expanded = df_expanded.fillna(0)
    
    # 验证特征列是否存在
    required_features = [
        '开盘', '收盘', '成交量', '涨跌幅',
        'MA5_Close', 'MA20_Close', 'Return_5d', 'RSI_14', 'Vol_20d', 'MACD'
    ]
    
    missing_features = [f for f in required_features if f not in df_expanded.columns]
    if missing_features:
        raise ValueError(f"缺少以下特征列: {missing_features}")
    
    print(f"特征工程完成！生成 {len(required_features)} 个特征")
    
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