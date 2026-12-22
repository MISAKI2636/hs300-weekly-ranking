# code/train.py
import os
import torch
import pandas as pd
import numpy as np
from model import get_chronos_model

def train_and_predict(data_dir="../data", output_dir="../output"):
    # 1. 加载模型
    pipeline = get_chronos_model(model_size="small")
    
    # 2. 读取训练数据
    # 假设你在 data 目录下存放了训练用的 csv 文件
    # 这里你需要将 "hs300_2years.csv" 替换为你实际用于训练的文件名
    data_path = os.path.join(data_dir, "train.csv") 
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"[!] 未找到训练数据：{data_path}。请检查文件名是否正确。")
        
    print(f"[*] 读取训练数据: {data_path}")
    df = pd.read_csv(data_path)
    
    # 智能列名适配：兼容 Baostock 默认英文列名 ('code', 'date', 'open') 和中文列名
    ticker_col = 'code' if 'code' in df.columns else '股票代码'
    date_col = 'date' if 'date' in df.columns else '日期'
    open_col = 'open' if 'open' in df.columns else '开盘'
    
    df = df.sort_values(by=[ticker_col, date_col])
    tickers = df[ticker_col].unique()
    
    context_length = 256  # 输入的上下文长度 (过去256个交易日)
    prediction_length = 5 # 预测 T+1 到 T+5
    
    forecasts = {}
    print(f"[*] 开始对 {len(tickers)} 只股票进行未来 5 天收益率推理...")
    
    # 3. 批量推理防爆显存 (Batch Size 32 适配 8G VRAM)
    batch_size = 32
    for i in range(0, len(tickers), batch_size):
        batch_tickers = tickers[i:i+batch_size]
        batch_context = []
        
        for ticker in batch_tickers:
            ticker_data = df[df[ticker_col] == ticker][open_col].values[-context_length:]
            # 兼容上市不足 256 天的次新股
            if len(ticker_data) == 0:
                ticker_data = np.array([0.0]) 
            batch_context.append(torch.tensor(ticker_data, dtype=torch.float32))
        
        with torch.no_grad():
            batch_forecast = pipeline.predict(
                batch_context,
                prediction_length=prediction_length,
                num_samples=20 
            )
            
        median_forecast = np.quantile(batch_forecast.cpu().numpy(), 0.5, axis=1)
        
        for idx, ticker in enumerate(batch_tickers):
            pred_prices = median_forecast[idx]
            p_t1_open = pred_prices[0]
            p_t5_open = pred_prices[4]
            
            if p_t1_open > 0:
                expected_return = (p_t5_open - p_t1_open) / p_t1_open
                forecasts[ticker] = expected_return

    # 4. 动态权重分配策略 (Proportional Weighting)
    print("[*] 正在根据预期收益率动态分配权重...")
    sorted_forecasts = sorted(forecasts.items(), key=lambda x: x[1], reverse=True)
    
    top_stocks = []
    total_positive_return = 0.0
    
    # 严格遵循赛题：不超过 5 只，且只有当预期收益大于 0 时才买入
    for ticker, expected_ret in sorted_forecasts:
        if expected_ret > 0 and len(top_stocks) < 5:
            top_stocks.append((ticker, expected_ret))
            total_positive_return += expected_ret

    portfolio = []
    if total_positive_return > 0:
        # 收益率越高的股票，分配的权重越大
        weights = [ret / total_positive_return for _, ret in top_stocks]
        weights = [round(w, 4) for w in weights] # 保留 4 位小数
        
        # 修正由于浮点数四舍五入导致的微小误差，确保总和绝不大于 1.0
        if sum(weights) > 1.0:
            max_idx = weights.index(max(weights))
            weights[max_idx] -= (sum(weights) - 1.0)
            weights[max_idx] = round(weights[max_idx], 4)
            
        for idx, (ticker, _) in enumerate(top_stocks):
            # 处理 Baostock 特有前缀，例如 'sh.600036' -> '600036'
            ticker_str = str(ticker).split('.')[-1]
            # 补齐 6 位数字，严格遵守赛题输出规范
            stock_id = ticker_str.zfill(6) 
            
            portfolio.append({
                "stock_id": stock_id,
                "weight": weights[idx]
            })
    else:
        print("[!] 警告：系统预测未来 5 天大盘全绿（所有预期收益均<=0），空仓避险！")

    # 5. 保存为赛题要求的 result.csv
    portfolio_df = pd.DataFrame(portfolio, columns=["stock_id", "weight"])
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "result.csv")
    
    # 严格指定 utf-8 编码，不要输出 dataframe 的 index 列
    portfolio_df.to_csv(out_path, index=False, encoding='utf-8')
    
    print(f"\n[*] 策略执行完毕！结果已按赛题要求导出至: {out_path}")
    print("\n----- 最终提交的投资组合 -----")
    print(portfolio_df if not portfolio_df.empty else "空仓保留现金 (权重 0)")

if __name__ == "__main__":
    # 在你的项目目录结构中，假设在根目录运行 python code/train.py 
    train_and_predict(data_dir="data", output_dir="output")