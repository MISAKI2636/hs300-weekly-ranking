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
    from config import config as cfg  # 兼容官方的 config 字典
except ImportError:
    cfg = {}

from config import * 
from model import StockGRU
from utils import preprocess_test_data
from feature_engineering import add_technical_indicators

def main():
    # 1. 路径配置 (融合官方规范和你本地习惯)
    data_dir = cfg.get('data_path', './data')
    model_dir = cfg.get('output_dir', './model')
    
    data_file = os.path.join(data_dir, 'train_expanded_with_hk.csv')
    gru_model_path = os.path.join(model_dir, 'gru_model.pth')
    xgb_model_path = os.path.join(model_dir, 'xgb_models.pkl')
    output_path = os.path.join('./output/', 'result.csv')  # 官方要求输出在 ./output/

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"找不到数据文件: {data_file}")
        
    print(">>> [Predict] 正在读取官方下发的历史数据集 (train.csv)...")
    raw_df = pd.read_csv(data_file)
    
    # 确保股票代码是 6 位字符串格式
    if '股票代码' in raw_df.columns:
        raw_df['股票代码'] = raw_df['股票代码'].astype(str).str.zfill(6)

    print(">>>[Predict]正在动态计算技术指标...")
    raw_df = add_technical_indicators(raw_df)
    
    raw_df['日期'] = pd.to_datetime(raw_df['日期'])
    latest_date = raw_df['日期'].max()
    print(f">>> [Predict] 数据集中最新日期为: {latest_date.date()} (预测T+1到T+5)")

    # 2. 截取推理所需的历史切片
    # 为了保证你的波动率计算 (volatility_210d) 和 GRU (SEQ_LEN) 都有足够数据
    try:
        required_len = max(VOL_WINDOW, 32) # 取你 config 中定义的最大窗口
    except NameError:
        required_len = 210  # 兜底长度
        
    print(f">>> [Predict] 为每只股票截取最后 {required_len} 天的历史数据...")
    df_history = raw_df.groupby('股票代码').tail(required_len).reset_index(drop=True)
    
    # 3. 数据清洗与特征工程
    cols_to_convert = list(set(FEATURES + ['涨跌幅'])) 
    for col in cols_to_convert:
        if col in df_history.columns:
            df_history[col] = pd.to_numeric(df_history[col], errors='coerce')
            
    df_history = df_history.fillna(method='ffill').fillna(0)

    print(">>> [Predict] 调用 utils 提取最新测试特征...")
    X_test, info_df = preprocess_test_data(df_history)
    print(f">>> [Predict] 提取完毕，X_test 形状: {X_test.shape}")
    
    if len(X_test) == 0:
        raise ValueError("X_test 为空！请检查 preprocess_test_data 逻辑。")
    X_test = X_test.astype('float32')

    # ==========================================
    # 阶段一：GRU 提取时序特征
    # ==========================================
    print("\n>>> [Predict] 加载 GRU 模型提取特征...")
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
    # 阶段二：XGBoost 收益预测
    # ==========================================
    print("\n>>> [Predict] 加载 XGBoost 波动率分组模型进行收益预测...")
    with open(xgb_model_path, 'rb') as f:
        xgb_models = pickle.load(f)
        
    info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, labels=['低', '中', '高'], duplicates='drop')
    xgb_features = [f"orig_{f}" for f in FEATURES] + ['gru_pred_pct_chg']
    
    info_df['xgb_pred_pct_chg'] = 0.0
    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group]
        if len(group_df) == 0: continue
            
        X_xgb = group_df[xgb_features].values
        model = xgb_models[group]
        info_df.loc[group_df.index, 'xgb_pred_pct_chg'] = model.predict(X_xgb)

    # ==========================================
    # 阶段三：生成并保存赛题要求的 result.csv
    # ==========================================
    latest_df = info_df.sort_values(by='xgb_pred_pct_chg', ascending=False)
    positive_df = latest_df[latest_df['xgb_pred_pct_chg'] > 0]
    
    if len(positive_df) == 0:
        print(">>> [Warning] 所有股票预测收益均为负，使用兜底策略 (均等权重 0.2)")
        top_5 = latest_df.head(5).copy()
        top_5['weight'] = 0.2
    else:
        top_5 = positive_df.head(5).copy()
        weight_sum = top_5['xgb_pred_pct_chg'].sum()
        
        # 按预测收益率等比例分配权重
        if weight_sum > 0:
            top_5['weight'] = top_5['xgb_pred_pct_chg'] / weight_sum
        else:
            top_5['weight'] = 1.0 / len(top_5)
    
    # 强制校验：权重和不能超过 1 [cite: 17, 18]
    total_weight = top_5['weight'].sum()
    if total_weight > 1.0:
        top_5['weight'] = top_5['weight'] / total_weight

    result_df = pd.DataFrame({
        'stock_id': top_5['股票代码'], 
        'weight': top_5['weight'].round(4)
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"\n>>> [Done] 预测执行完成！")
    print(f">>> 预测组合名单：\n{result_df}")
    print(f">>> 结果已成功写入: {output_path}")

if __name__ == '__main__':
    # 兼容官方可能会用的多进程启动方式
    import multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()