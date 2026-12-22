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
        
        # ========== V4新增高价值特征 ==========
        
        # 8. 量价背离因子（Price-Volume Divergence）
        # 原理：价格上涨但成交量萎缩预示反转，或价格下跌但成交量放大预示反弹
        price_momentum_5d = group['涨跌幅'].rolling(window=5, min_periods=1).mean()
        volume_momentum_5d = group['Vol_Ratio_20d'].rolling(window=5, min_periods=1).mean()
        group['Price_Vol_Divergence'] = price_momentum_5d * (-volume_momentum_5d)
        
        # 9. 布林带挤压因子（Bollinger Squeeze）
        # 原理：布林带宽度收窄预示即将突破
        bb_middle = group['收盘'].rolling(window=20, min_periods=1).mean()
        bb_std = group['收盘'].rolling(window=20, min_periods=1).std()
        bb_upper = bb_middle + 2 * bb_std
        bb_lower = bb_middle - 2 * bb_std
        bb_width = (bb_upper - bb_lower) / (bb_middle + 1e-8)
        bb_width_ma = bb_width.rolling(window=50, min_periods=1).mean()
        group['BB_Squeeze'] = bb_width / (bb_width_ma + 1e-8)
        
        # 10. 资金流向指标（Money Flow Index, MFI）
        # 原理：结合成交量的RSI，更能反映主力资金进出
        if all(col in group.columns for col in ['最高', '最低', '收盘']):
            typical_price = (group['最高'] + group['最低'] + group['收盘']) / 3
            raw_money_flow = typical_price * group['成交量']
            positive_flow = raw_money_flow.where(typical_price > typical_price.shift(1), 0)
            negative_flow = raw_money_flow.where(typical_price < typical_price.shift(1), 0)
            positive_mf = positive_flow.rolling(window=14, min_periods=1).sum()
            negative_mf = negative_flow.rolling(window=14, min_periods=1).sum()
            mf_ratio = positive_mf / (negative_mf + 1e-8)
            group['MFI_14'] = 100 - (100 / (1 + mf_ratio))
        else:
            group['MFI_14'] = group['RSI_14']
        
        # 11. 波动率偏度（Volatility Skew）
        # 原理：收益率分布的偏度，正偏度表示右尾厚（易暴涨），负偏度表示左尾厚（易暴跌）
        group['Vol_Skew'] = group['涨跌幅'].rolling(window=20, min_periods=3).skew().fillna(0)
        
        # 12. 动量加速度（Momentum Acceleration）
        # 原理：动量的变化率，捕捉趋势的加速或减速
        momentum_10d = group['收盘'].pct_change(10)
        momentum_5d = group['收盘'].pct_change(5)
        group['Momentum_Accel'] = (momentum_5d - momentum_10d.shift(5)).fillna(0)
        
        return group
    
    print("正在进行特征工程（V4优化版）...")
    print("原有10个核心特征 + V4新增5个高价值因子")
    print("新增因子: Price_Vol_Divergence, BB_Squeeze, MFI_14, Vol_Skew, Momentum_Accel")
    
    # 应用分组计算
    df_expanded = df.groupby('股票代码', group_keys=True).apply(calculate_features).reset_index(drop=True)
    
    # 【关键】用0填充NaN，绝对不使用bfill避免未来函数
    df_expanded = df_expanded.fillna(0)
    
    # 验证特征列是否存在（V4优化：扩展到15个核心特征）
    required_features = [
        '涨跌幅', 'K_Entity', 'Vol_Ratio_20d', 'Bias_5d', 'Bias_20d', 
        'Return_5d', 'RSI_14', 'Vol_20d_pct', 'MACD_norm', '换手率',
        # V4新增5个高价值因子
        'Price_Vol_Divergence', 'BB_Squeeze', 'MFI_14', 'Vol_Skew', 'Momentum_Accel'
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