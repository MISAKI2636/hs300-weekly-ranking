#!/usr/bin/env python3
"""
为沪深300成分股补充情绪与另类特征 (基于 AkShare)
- 读取已有的 stock_data.csv
- 补充宏观晴雨表：北向资金流入、全球恐慌指数 (VIX)
- 特征工程：自动对齐时间序列并处理缺失值
"""

import akshare as ak
import pandas as pd
import os
from datetime import datetime

def get_macro_sentiment_features(start_date_str, end_date_str):
    """
    获取宏观情绪晴雨表特征
    """
    print("正在通过 AkShare 获取宏观情绪指标...")
    
    # 将 YYYY-MM-DD 转为 AkShare 需要的 YYYYMMDD 格式
    start_str = start_date_str.replace("-", "")
    end_str = end_date_str.replace("-", "")
    
    # 1. 北向资金 (Smart Money 情绪指标，对沪深300极具指导意义)
    try:
        print("  -> 拉取北向资金历史数据...")
        hsgt_df = ak.stock_hsgt_hist_em(symbol="北向资金")
        hsgt_df = hsgt_df.rename(columns={
            "日期": "日期_dt", 
            "当日资金流入": "北向资金净流入(亿)"
        })
        # 转换日期并过滤时间范围
        hsgt_df['日期_dt'] = pd.to_datetime(hsgt_df['日期_dt'])
        # 数据单位转换为亿，方便模型学习
        hsgt_df['北向资金净流入(亿)'] = hsgt_df['北向资金净流入(亿)'] / 10000 
        hsgt_df = hsgt_df[['日期_dt', '北向资金净流入(亿)']]
    except Exception as e:
        print(f"  ✗ 获取北向资金失败: {e}")
        hsgt_df = pd.DataFrame(columns=['日期_dt', '北向资金净流入(亿)'])

    # 2. VIX 恐慌指数 (采用标普500 VIX作为全球宏观风险偏好映射)
    try:
        print("  -> 正在通过 Yahoo Finance 拉取全球恐慌指数(VIX)...")
        import yfinance as yf
        
        # yfinance 的 end 日期是“左闭右开”的，为了防止丢失最后一天数据，不传 end 默认拉取至最新
        vix_data = yf.download("^VIX", start=start_date_str)
        vix_df = vix_data.reset_index()[['Date', 'Close']]
        
        # 兼容 yfinance 新版可能会返回的 MultiIndex (多层表头)
        if isinstance(vix_df.columns, pd.MultiIndex):
            vix_df.columns = ['日期_dt', 'VIX恐慌指数']
        else:
            vix_df.rename(columns={'Date': '日期_dt', 'Close': 'VIX恐慌指数'}, inplace=True)
            
        # 移除 yfinance 自带的美东时区信息，确保后续与基础数据的 dt 能严谨对齐
        vix_df['日期_dt'] = pd.to_datetime(vix_df['日期_dt']).dt.tz_localize(None)
        
    except Exception as e:
        print(f"  ✗ 获取VIX失败: {e}")
        vix_df = pd.DataFrame(columns=['日期_dt', 'VIX恐慌指数'])

    # 按照日期合并宏观特征
    # 生成一个完整的目标日期序列作为基底，确保没有日期遗漏
    date_range = pd.date_range(start=start_date_str, end=end_date_str)
    macro_df = pd.DataFrame({'日期_dt': date_range})
    
    # 依次左连接各个宏观特征
    macro_df = pd.merge(macro_df, hsgt_df, on='日期_dt', how='left')
    macro_df = pd.merge(macro_df, vix_df, on='日期_dt', how='left')
    
    # 关键特征工程：使用前向填充(ffill)处理由于节假日或接口导致的缺失值
    macro_df = macro_df.sort_values('日期_dt').ffill()
    
    return macro_df

def merge_features_to_baseline(data_dir="./data"):
    """
    将提取的情绪特征与 baseline 的量价数据合并
    """
    input_path = os.path.join(data_dir, "stock_data.csv")
    output_path = os.path.join(data_dir, "stock_data_with_sentiment.csv")
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"未找到基础数据文件：{input_path}，请先运行 baseline 脚本。")
    
    print(f"\n加载基础数据: {input_path}")
    base_df = pd.read_csv(input_path)
    
    # 规范化基础数据的日期格式，以便严谨地进行 DataFrame Join
    base_df['日期_dt'] = pd.to_datetime(base_df['日期']).dt.normalize()
    
    start_date = base_df['日期_dt'].min().strftime('%Y-%m-%d')
    end_date = base_df['日期_dt'].max().strftime('%Y-%m-%d')
    print(f"检测到数据时间跨度: {start_date} 至 {end_date}")
    
    # 1. 获取宏观情绪数据
    macro_df = get_macro_sentiment_features(start_date, end_date)
    
    # 2. 执行合并 (Left Join)
    print("\n正在进行特征截面拼接 (Left Join)...")
    merged_df = pd.merge(base_df, macro_df, on='日期_dt', how='left')
    
    # 3. 清理临时列并重排序列
    merged_df = merged_df.drop(columns=['日期_dt'])
    
    # 检查缺失值情况
    missing_vix = merged_df['VIX恐慌指数'].isnull().sum()
    if missing_vix > 0:
        print(f"警告: 仍有 {missing_vix} 行缺失 VIX 数据，将使用均值插补填充。")
        merged_df['VIX恐慌指数'] = merged_df['VIX恐慌指数'].fillna(merged_df['VIX恐慌指数'].mean())
        
    missing_hsgt = merged_df['北向资金净流入(亿)'].isnull().sum()
    if missing_hsgt > 0:
        print(f"警告: 仍有 {missing_hsgt} 行缺失北向资金数据，将使用 0 填充。")
        merged_df['北向资金净流入(亿)'] = merged_df['北向资金净流入(亿)'].fillna(0)
    
    # 写入新文件
    merged_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print("=" * 60)
    print("特征融合完成！")
    print(f"新数据集已保存至: {output_path}")
    print("\n前 3 行特征预览:")
    print(merged_df[['股票代码', '日期', '收盘', '北向资金净流入(亿)', 'VIX恐慌指数']].head(3).to_string(index=False))

if __name__ == "__main__":
    merge_features_to_baseline()