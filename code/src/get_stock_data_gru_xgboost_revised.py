#!/usr/bin/env python3
"""
获取沪深300指数成分股历史数据 (AKShare 平替版)
- 获取2026年2月20日沪深300的300个成分股
- 抓取每只股票从2015年至今的历史量价数据
- 使用 AKShare 平台 (解决 Baostock 断连问题)
- 保存格式: 股票代码,日期,开盘,收盘,最高,最低,成交量,成交额,振幅,涨跌额,换手率,涨跌幅
"""

import akshare as ak
import pandas as pd
from datetime import datetime
import os
import time

def get_hs300_stocks():
    """获取沪深300成分股列表 (使用 AKShare)"""
    print("正在获取沪深300成分股列表...")
    try:
        # AKShare 获取沪深300成分股
        df = ak.index_stock_cons(symbol="000300")
        # 将列名重命名，适配你原有的逻辑
        df = df.rename(columns={'品种代码': 'code', '品种名称': 'code_name'})
        print(f"获取到 {len(df)} 只沪深300成分股")
        return df
    except Exception as e:
        raise Exception(f"获取成分股失败: {e}")

def get_stock_history(stock_code, start_date, end_date):
    """获取单只股票历史数据 (使用 AKShare)"""
    # AKShare 需要的日期格式是 YYYYMMDD
    ak_start = start_date.replace('-', '')
    ak_end = end_date.replace('-', '')
    
    try:
        # adjust="hfq" 表示后复权
        df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", start_date=ak_start, end_date=ak_end, adjust="hfq")
        
        if df is None or df.empty:
            return None
            
        # AKShare 自带这些列: 日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, 振幅, 涨跌幅, 涨跌额, 换手率
        # 我们只需要加上股票代码，并整理一下列的顺序和日期格式
        df.insert(0, '股票代码', stock_code)
        
        # 转换日期格式为 YYYY/M/D 适配你的原有格式
        df['日期'] = pd.to_datetime(df['日期']).dt.strftime('%Y/%-m/%-d')
        
        # 统一列顺序
        columns = ['股票代码', '日期', '开盘', '收盘', '最高', '最低', 
                   '成交量', '成交额', '振幅', '涨跌额', '换手率', '涨跌幅']
        df = df[columns]
        
        return df
    except Exception as e:
        raise Exception(f"查询失败: {e}")

def get_existing_stocks(output_path):
    """获取已经保存的股票代码列表"""
    if not os.path.exists(output_path):
        return set()
    try:
        df = pd.read_csv(output_path)
        if '股票代码' in df.columns and len(df) > 0:
            # 确保读取出来的代码是6位字符串
            return set(df['股票代码'].astype(str).str.zfill(6).unique())
    except:
        pass
    return set()

def get_stock_date_range(output_path, stock_code, start_date=None, end_date=None):
    """获取某只股票在现有数据中的日期范围（保留你原有的优秀逻辑）"""
    if not os.path.exists(output_path):
        return None, None
    try:
        df = pd.read_csv(output_path)
        if '股票代码' not in df.columns or '日期' not in df.columns:
            return None, None
        stock_df = df[df['股票代码'].astype(str).str.zfill(6) == stock_code].copy()
        if len(stock_df) == 0:
            return None, None

        stock_df.loc[:, '日期_dt'] = pd.to_datetime(stock_df['日期'], format='%Y/%m/%d', errors='coerce')
        stock_df = stock_df.dropna(subset=['日期_dt'])
        if len(stock_df) == 0:
            return None, None

        if start_date is not None:
            start_dt = pd.to_datetime(start_date)
            stock_df = stock_df[stock_df['日期_dt'] >= start_dt]
        if end_date is not None:
            end_dt = pd.to_datetime(end_date)
            stock_df = stock_df[stock_df['日期_dt'] <= end_dt]
        if len(stock_df) == 0:
            return None, None

        return stock_df['日期_dt'].min().strftime('%Y-%m-%d'), stock_df['日期_dt'].max().strftime('%Y-%m-%d')
    except Exception as e:
        print(f"  警告: 读取股票 {stock_code} 现有日期范围失败: {e}")
        return None, None

def filter_data_by_date_range(df, start_date, end_date):
    """过滤DataFrame，仅保留目标时间窗内的数据"""
    if df is None or df.empty or '日期' not in df.columns:
        return df

    filtered = df.copy()
    filtered.loc[:, '日期_dt'] = pd.to_datetime(filtered['日期'], format='%Y/%m/%d', errors='coerce')
    filtered = filtered.dropna(subset=['日期_dt'])

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    filtered = filtered[(filtered['日期_dt'] >= start_dt) & (filtered['日期_dt'] <= end_dt)].copy()
    filtered = filtered.drop(columns=['日期_dt'])
    return filtered

def merge_stock_data(existing_df, new_df, stock_code):
    """合并现有数据和新数据，保持同一股票数据相邻"""
    if new_df is None or new_df.empty:
        return existing_df
    
    existing_df['股票代码_str'] = existing_df['股票代码'].astype(str).str.zfill(6)
    other_df = existing_df[existing_df['股票代码_str'] != stock_code].drop(columns=['股票代码_str'])
    stock_existing = existing_df[existing_df['股票代码_str'] == stock_code].drop(columns=['股票代码_str']) if stock_code in existing_df['股票代码_str'].values else pd.DataFrame()
    
    if not stock_existing.empty:
        stock_existing_copy = stock_existing.copy()
        new_df_copy = new_df.copy()
        stock_existing_copy['日期_dt'] = pd.to_datetime(stock_existing_copy['日期'], format='%Y/%m/%d')
        new_df_copy['日期_dt'] = pd.to_datetime(new_df_copy['日期'], format='%Y/%m/%d')
        
        combined = pd.concat([stock_existing_copy, new_df_copy], ignore_index=True)
        combined = combined.drop_duplicates(subset=['日期_dt'], keep='last')
        combined = combined.sort_values('日期_dt')
        combined = combined.drop(columns=['日期_dt'])
    else:
        combined = new_df
    
    result = pd.concat([other_df, combined], ignore_index=True)
    return result

def main():
    save_dir = "./data"
    os.makedirs(save_dir, exist_ok=True)
    
    start_date = "2023-01-01"
    end_date = "2026-05-22"
    output_path = os.path.join(save_dir, "stock_data.csv")
    
    print(f"目标数据时间范围: {start_date} 至 {end_date}")
    print(f"输出文件: {output_path}")
    print("=" * 60)
    
    existing_stocks = get_existing_stocks(output_path)
    if existing_stocks:
        print(f"发现已有数据，包含 {len(existing_stocks)} 只股票，将检查每只股票是否需要增量更新")
    
    try:
        # 1. 获取沪深300成分股
        hs300_df = get_hs300_stocks()
        hs300_list_path = os.path.join(save_dir, "hs300_stock_list.csv")
        hs300_df.to_csv(hs300_list_path, index=False, encoding='utf-8-sig')
        
        # 2. 读取现有数据（用于增量合并）
        existing_df = None
        if os.path.exists(output_path) and len(existing_stocks) > 0:
            try:
                existing_df = pd.read_csv(output_path)
                # 确保读取出来的代码统一为6位字符串
                existing_df['股票代码'] = existing_df['股票代码'].astype(str).str.zfill(6)
                raw_len = len(existing_df)
                existing_df = filter_data_by_date_range(existing_df, start_date, end_date)
                print(f"  已加载现有数据: {len(existing_df)} 条记录 (原 {raw_len} 条)")
            except Exception as e:
                print(f"  警告: 读取现有数据失败: {e}")
        
        # 统计信息
        failed_stocks = []
        total = len(hs300_df)
        success_count = 0
        new_stock_count = 0
        incremental_count = 0
        total_new_records = 0
        
        for idx, row in hs300_df.iterrows():
            pure_code = str(row.get('code', '')).zfill(6)
            stock_name = row.get('code_name', '')
            
            existing_min_date, existing_max_date = get_stock_date_range(output_path, pure_code, start_date, end_date)
            
            if existing_min_date and existing_max_date:
                need_early = existing_min_date > start_date
                need_late = existing_max_date < end_date
                
                if not need_early and not need_late:
                    print(f"\n[{idx+1}/{total}] {pure_code} {stock_name} - 数据已完整 ({existing_min_date} 至 {existing_max_date})，跳过")
                    continue
                
                print(f"\n[{idx+1}/{total}] {pure_code} {stock_name} - 增量更新")
                fetch_ranges = []
                if need_early:
                    fetch_start = start_date
                    fetch_end = (datetime.strptime(existing_min_date, '%Y-%m-%d') - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                    fetch_ranges.append((fetch_start, fetch_end, "早期"))
                if need_late:
                    late_start = datetime.strptime(existing_max_date, '%Y-%m-%d') + pd.Timedelta(days=1)
                    fetch_start = max(pd.to_datetime(start_date), pd.to_datetime(late_start)).strftime('%Y-%m-%d')
                    fetch_end = end_date
                    fetch_ranges.append((fetch_start, fetch_end, "近期"))
            else:
                print(f"\n[{idx+1}/{total}] {pure_code} {stock_name} - 全新获取")
                fetch_ranges = [(start_date, end_date, "全量")]
            
            try:
                all_new_data = []
                for fetch_start, fetch_end, period_name in fetch_ranges:
                    print(f"  获取{period_name}数据: {fetch_start} 至 {fetch_end}")
                    stock_data = get_stock_history(pure_code, fetch_start, fetch_end)
                    if stock_data is not None and not stock_data.empty:
                        all_new_data.append(stock_data)
                
                if all_new_data:
                    new_data = pd.concat(all_new_data, ignore_index=True)
                    
                    if existing_df is not None and len(existing_df) > 0:
                        existing_df = merge_stock_data(existing_df, new_data, pure_code)
                        existing_df.to_csv(output_path, index=False, encoding='utf-8-sig')
                        incremental_count += 1
                    else:
                        new_data.to_csv(output_path, index=False, encoding='utf-8-sig')
                        existing_df = new_data
                        new_stock_count += 1
                    
                    total_new_records += len(new_data)
                    success_count += 1
                    print(f"  ✓ 获取成功，新增 {len(new_data)} 条记录")
                else:
                    print(f"  ✗ 无新数据")
                    
            except Exception as e:
                print(f"  ✗ 失败: {e}")
                failed_stocks.append((pure_code, stock_name))
            
            # 适度休眠，防止请求过快被封IP
            if success_count > 0 and success_count % 15 == 0:
                print(f"\n  --- 已处理 {success_count} 只，暂停2秒防封禁 ---")
                time.sleep(2)
        
        # 显示结果和验证逻辑 (保持不变)
        print("\n" + "=" * 60)
        print("本次运行完成!")
        print(f"  - 全新获取: {new_stock_count} 只股票")
        print(f"  - 增量更新: {incremental_count} 只股票")
        print(f"  - 失败: {len(failed_stocks)} 只股票")
        print(f"  - 新增记录: {total_new_records}")
        
    except Exception as e:
        print(f"程序运行发生致命错误: {e}")

if __name__ == "__main__":
    main()