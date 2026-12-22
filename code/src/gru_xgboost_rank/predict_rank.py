import os
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import warnings
import pickle
warnings.filterwarnings('ignore')

# 导入你的配置、模型和工具函数
try:
    from config import config as cfg
except ImportError:
    cfg = {}

from config_rank import * 
from model import StockGRU
from utils_rank import preprocess_test_data
from feature_engineering import add_technical_indicators

def main():
    # 1. 路径配置
    data_dir = cfg.get('data_path', './data')
    model_dir = './model_rank'  # 【修改】使用 Rank 模型目录
    
    data_file = os.path.join(data_dir, 'train_expanded_with_hk.csv')
    gru_model_path = os.path.join(model_dir, 'gru_model_rank.pth')
    xgb_model_path = os.path.join(model_dir, 'xgb_models_rank.pkl')
    output_path = os.path.join('./output/', 'result.csv')

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"找不到数据文件: {data_file}")
        
    print(">>> [Predict Rank] 正在读取历史数据集...")
    raw_df = pd.read_csv(data_file)
    
    if '股票代码' in raw_df.columns:
        raw_df['股票代码'] = raw_df['股票代码'].astype(str).str.zfill(6)

    print(">>> [Predict Rank] 正在动态计算技术指标...")
    raw_df = add_technical_indicators(raw_df)
    
    raw_df['日期'] = pd.to_datetime(raw_df['日期'])
    latest_date = raw_df['日期'].max()
    print(f">>> [Predict Rank] 数据集中最新日期为: {latest_date.date()} (预测T+1到T+5)")

    # 2. 截取推理所需的历史切片
    try:
        required_len = max(VOL_WINDOW, 32)
    except NameError:
        required_len = 210
        
    print(f">>> [Predict Rank] 为每只股票截取最后 {required_len} 天的历史数据...")
    df_history = raw_df.groupby('股票代码').tail(required_len).reset_index(drop=True)
    
    # 3. 数据清洗
    cols_to_convert = list(set(FEATURES + ['涨跌幅'])) 
    for col in cols_to_convert:
        if col in df_history.columns:
            df_history[col] = pd.to_numeric(df_history[col], errors='coerce')
            
    df_history = df_history.fillna(method='ffill').fillna(0)

    print(">>> [Predict Rank] 调用 utils_rank 提取最新测试特征...")
    X_test, info_df = preprocess_test_data(df_history)
    print(f">>> [Predict Rank] 提取完毕，X_test 形状: {X_test.shape}")
    
    if len(X_test) == 0:
        raise ValueError("X_test 为空！请检查 preprocess_test_data 逻辑。")
    X_test = X_test.astype('float32')

    # ==========================================
    # 阶段一：GRU 提取时序特征
    # ==========================================
    print("\n>>> [Predict Rank] 加载 GRU 模型提取特征...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, 
                         num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, 
                         dropout=GRU_DROPOUT).to(device)
    gru_model.load_state_dict(torch.load(gru_model_path, map_location=device))
    gru_model.eval()
    
    gru_features_list = []
    with torch.no_grad():
        for i in range(0, len(X_test), GRU_BATCH_SIZE):
            batch_x = torch.FloatTensor(X_test[i : i + GRU_BATCH_SIZE]).to(device)
            batch_preds = gru_model(batch_x).cpu().numpy()
            gru_features_list.append(batch_preds)
            
    gru_features = np.concatenate(gru_features_list, axis=0)
    info_df['gru_pred_pct_chg'] = gru_features.flatten()

    # ==========================================
    # 阶段二：XGBoost Rank 模型预测
    # ==========================================
    print("\n>>> [Predict Rank] 加载 XGBoost Rank 模型进行预测...")
    with open(xgb_model_path, 'rb') as f:
        xgb_models = pickle.load(f)
        
    info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, labels=['低', '中', '高'], duplicates='drop')
    xgb_features = [f"orig_{f}" for f in FEATURES] + ['gru_pred_pct_chg']
    
    info_df['xgb_pred_rank_score'] = 0.0
    
    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group]
        if len(group_df) == 0: 
            continue
            
        X_xgb = group_df[xgb_features].values
        model = xgb_models[group]
        
        # ==========================================
        # 【Rank 推理】使用 xgb.DMatrix 进行预测
        # ==========================================
        dtest = xgb.DMatrix(X_xgb)
        predictions = model.predict(dtest)
        
        info_df.loc[group_df.index, 'xgb_pred_rank_score'] = predictions
        
        print(f"[{group}波动率组] 预测完成, 样本数: {len(group_df)}, 得分范围: [{predictions.min():.4f}, {predictions.max():.4f}]")

    # ==========================================
    # 阶段三：生成并保存结果（V4优化：风险平价权重分配）
    # ==========================================
    print("\n>>> [Predict Rank] 生成最终预测结果（V4风险调整版）...")
    
    # 按照 Rank 得分降序排列
    latest_df = info_df.sort_values(by='xgb_pred_rank_score', ascending=False)
    
    # 置信度过滤：只选择得分大于中位数的股票
    score_median = latest_df['xgb_pred_rank_score'].median()
    confident_stocks = latest_df[latest_df['xgb_pred_rank_score'] > score_median]
    
    if len(confident_stocks) == 0:
        print(">>> [Warning] 无高置信度股票，降级使用Top5")
        confident_stocks = latest_df.head(5)
    
    # 选择得分最高的前5只股票
    top_5 = confident_stocks.head(5).copy()
    
    # ==========================================
    # V4优化：风险平价权重分配
    # ==========================================
    # 1. 基础权重：按得分的平方根（降低头部集中）
    scores = top_5['xgb_pred_rank_score'].values
    if scores.max() > scores.min():
        # 归一化到0-1
        scores_normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    else:
        scores_normalized = np.ones(len(scores)) / len(scores)
    
    base_weights = np.sqrt(scores_normalized + 1e-8)
    base_weights = base_weights / base_weights.sum()
    
    # 2. 波动率调整：高波动率股票降低权重
    volatilities = top_5['volatility_210d'].values
    vol_adjusted_weights = base_weights / (volatilities + 1e-8)
    vol_adjusted_weights = vol_adjusted_weights / vol_adjusted_weights.sum()
    
    # 3. 应用最大权重约束（防止单只股票占比过高）
    MAX_SINGLE_WEIGHT = 0.35  # 单只最多35%
    vol_adjusted_weights = np.minimum(vol_adjusted_weights, MAX_SINGLE_WEIGHT)
    vol_adjusted_weights = vol_adjusted_weights / vol_adjusted_weights.sum()
    
    top_5['weight'] = vol_adjusted_weights
    
    # 4. 置信度检查：如果平均得分过低，保留现金
    avg_score = top_5['xgb_pred_rank_score'].mean()
    score_threshold = latest_df['xgb_pred_rank_score'].quantile(0.6)  # 60分位数
    
    if avg_score < score_threshold:
        cash_ratio = 0.2  # 保留20%现金
        print(f">>> [Info] 平均置信度较低({avg_score:.4f} < {score_threshold:.4f})，保留{cash_ratio*100:.0f}%现金")
        top_5['weight'] = top_5['weight'] * (1 - cash_ratio)
    
    # 5. 最终校验：权重和不能超过 1
    total_weight = top_5['weight'].sum()
    if total_weight > 1.0:
        top_5['weight'] = top_5['weight'] / total_weight
    
    print(f">>> [Info] 最终股票仓位: {top_5['weight'].sum():.4f}, 现金仓位: {1 - top_5['weight'].sum():.4f}")

    result_df = pd.DataFrame({
        'stock_id': top_5['股票代码'], 
        'weight': top_5['weight'].round(4)
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"\n>>> [Done] Rank 预测执行完成！")
    print(f">>> 预测组合名单：")
    print(result_df)
    print(f">>> 结果已成功写入: {output_path}")
    
    # 打印详细得分信息
    print(f"\n>>> Top 5 股票详细信息：")
    for idx, row in top_5.iterrows():
        print(f"  {row['股票代码']}: Rank得分={row['xgb_pred_rank_score']:.4f}, 权重={row['weight']:.4f}")

if __name__ == '__main__':
    import multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()