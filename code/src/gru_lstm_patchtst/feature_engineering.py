import pandas as pd
import numpy as np

def add_technical_indicators(df):
    """
    对股票数据进行特征升维
    注意：为了防止不同股票之间的数据污染，必须按 '股票代码' 分组计算
    """
    # 确保按照股票代码和日期排序，这是时序分析的基础
    df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
    
    def calculate_features(group):
        # 1. 移动平均线 (Moving Averages)
        group['MA5_Close'] = group['收盘'].rolling(window=5, min_periods=1).mean()
        group['MA10_Close'] = group['收盘'].rolling(window=10, min_periods=1).mean()
        group['MA20_Close'] = group['收盘'].rolling(window=20, min_periods=1).mean()
        
        # 成交量均线
        group['MA5_Volume'] = group['成交量'].rolling(window=5, min_periods=1).mean()
        
        # 2. 价格动量 (Price Momentum) - 相比前一天的变化率
        group['Return_1d'] = group['收盘'].pct_change(1).fillna(0)
        group['Return_5d'] = group['收盘'].pct_change(5).fillna(0)
        
        # 3. 相对强弱指标 (RSI 14天) - 修正为标准的 EWMA (指数移动平均) 算法
        delta = group['收盘'].diff()
        gain = delta.where(delta > 0, 0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / (loss + 1e-8)  # 加上平滑项防止除以0
        group['RSI_14'] = 100 - (100 / (1 + rs))
        
        # 4. 波动率 (20天滚动标准差)
        group['Vol_20d'] = group['收盘'].rolling(window=20, min_periods=1).std().fillna(0)
        
        # 5. MACD (12, 26, 9)
        exp1 = group['收盘'].ewm(span=12, adjust=False).mean()
        exp2 = group['收盘'].ewm(span=26, adjust=False).mean()
        group['MACD'] = exp1 - exp2
        group['MACD_Signal'] = group['MACD'].ewm(span=9, adjust=False).mean()
        group['MACD_Hist'] = group['MACD'] - group['MACD_Signal']
        
        # ====== 新增特征：充分利用OHLC和成交额 ======
        
        # 6. K线日内形态特征
        # 实体大小比例 (收盘 - 开盘) / 开盘
        group['K_Body'] = (group['收盘'] - group['开盘']) / group['开盘']
        # 上影线比例 (最高 - max(收,开)) / 开盘
        group['Upper_Shadow'] = (group['最高'] - group[['收盘', '开盘']].max(axis=1)) / group['开盘']
        # 下影线比例 (min(收,开) - 最低) / 开盘
        group['Lower_Shadow'] = (group[['收盘', '开盘']].min(axis=1) - group['最低']) / group['开盘']
        
        # 7. 量价特征 (VWAP 变动率)
        # 估算当日加权均价，并计算其单日变动率
        vwap = group['成交额'] / (group['成交量'] + 1e-8)
        group['VWAP_Change'] = vwap.pct_change(1).fillna(0)
        
        return group

    # 应用分组计算
    print("正在进行特征升维...")
    # 【修复】将 group_keys=False 改为 group_keys=True，并 reset_index 保留 '股票代码' 列
    df_expanded = df.groupby('股票代码', group_keys=True).apply(calculate_features).reset_index(drop=True)
    
    # 【重点修改】绝对不要使用 bfill() 引入未来函数数据泄露
    # 直接用 0 填充因滚动计算在序列初期产生的 NaN 值
    df_expanded = df_expanded.fillna(0)
    
    return df_expanded

if __name__ == "__main__":
    # 处理训练集
    print("处理训练集数据...")
    train_df = pd.read_csv('./data/train.csv')
    train_df = add_technical_indicators(train_df)
    train_df.to_csv('./data/train_expanded.csv', index=False, encoding='utf-8-sig')
    
    # 处理测试集
    print("处理测试集数据...")
    test_df = pd.read_csv('./data/test.csv')
    test_df = add_technical_indicators(test_df)
    test_df.to_csv('./data/test_expanded.csv', index=False, encoding='utf-8-sig')
    
    print("数据升维完成！")
