import pandas as pd
import numpy as np
import os

def format_raw_northbound(input_file, output_file):
    print(f">>> 开始格式化原始北向数据: {input_file}")
    
    # 1. 兼容读取 CSV 和 Excel，处理中文字符集
    if input_file.endswith('.csv'):
        try:
            df = pd.read_csv(input_file, encoding='utf-8-sig')
        except UnicodeDecodeError:
            df = pd.read_csv(input_file, encoding='gbk')
    else:
        df = pd.read_excel(input_file)
        
    print(f"原始表头: {df.columns.tolist()}")
    
    # 2. 智能重命名表头，修复匹配冲突
    rename_dict = {}
    for col in df.columns:
        col_str = str(col).strip()
        if '日期' in col_str:
            rename_dict[col_str] = '交易日期'
        elif '类型' in col_str:
            rename_dict[col_str] = '类型'
        # 【修复1】优先匹配“占比”，防止被拦截
        elif '额占比' in col_str and not any(x in col_str for x in ['买', '卖', '净']):
            rename_dict[col_str] = '成交额占比(%)'
        # 【修复2】匹配成交额时，严格排除“占比”字眼
        elif ('额(亿元' in col_str or '成交额' in col_str) and '占比' not in col_str and not any(x in col_str for x in ['买', '卖', '净']):
            rename_dict[col_str] = '成交额(亿元,CNY)'
            
    df = df.rename(columns=rename_dict)
    
    # 检查必需的列
    required_cols = ['交易日期', '类型', '成交额(亿元,CNY)', '成交额占比(%)']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"无法从原表中提取出必需的列: {missing}，请核对原始文件！\n当前重命名后的表头为: {df.columns.tolist()}")
        
    # 只保留下游需要的核心特征
    df = df[required_cols].copy()
    
    # 3. 过滤类型：只保留“沪股通”和“深股通”，剔除“港股通”
    df = df[df['类型'].isin(['沪股通', '深股通'])]
    
    # 4. 修复 ######## 日期问题
    if df['交易日期'].astype(str).str.contains('#').any():
        raise ValueError(
            "\n[严重错误] 检测到交易日期包含 '########'。\n"
            "原因：从 Excel 另存为 CSV 时列宽不足导致数据丢失。\n"
            "解决办法：请重新打开原始 Excel 文件，拉宽日期列后再保存。"
        )
    
    # 标准化时间格式
    df['交易日期'] = pd.to_datetime(df['交易日期']).dt.strftime('%Y-%m-%d')
    df = df.dropna(subset=['交易日期'])
    
    # 5. 数据清洗：去掉可能的千分位逗号并转为浮点数
    for col in ['成交额(亿元,CNY)', '成交额占比(%)']:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace(',', '', regex=False).astype(float)
            
    # 按日期排好序
    df = df.sort_values(by=['交易日期', '类型']).reset_index(drop=True)
    
    # 6. 保存输出
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f">>> 提取出 {len(df)} 条 A 股北向资金记录。")
    print(f">>> 转换成功！标准格式已保存至: {output_file}")
    print(f"清洗后表头: {df.columns.tolist()}")

if __name__ == "__main__":
    # 使用你当前的输入输出路径
    RAW_INPUT = "data/北向.xlsx" 
    STANDARD_OUTPUT = "data/northbound.csv"
    
    format_raw_northbound(RAW_INPUT, STANDARD_OUTPUT)