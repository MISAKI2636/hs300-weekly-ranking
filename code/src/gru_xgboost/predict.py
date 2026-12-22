import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import warnings
import os
import pickle
warnings.filterwarnings('ignore')

from config import *
from model import StockGRU
from utils import preprocess_test_data

def assign_vol_group(vol_series, bins):
    """使用预计算的分位数阈值进行波动率分组"""
    conditions = [
        vol_series <= bins[0],
        (vol_series > bins[0]) & (vol_series <= bins[1]),
        vol_series > bins[1]
    ]
    choices = ['低', '中', '高']
    return np.select(conditions, choices, default='中')

def test_pipeline(test_csv_path, train_csv_path="../data/train.csv"):
    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"找不到测试数据文件: {test_csv_path}")
    
    print(">>> [Test] 读取测试数据...")

    # 1. 读取测试集
    test_df = pd.read_csv(test_csv_path)
    # 2. 读取训练集（用于提供历史上下文）
    if os.path.exists(train_csv_path):
        train_df = pd.read_csv(train_csv_path)
        
        # 为了保证波动率计算准确，我们需要至少前 210 天的数据
        # 取每个股票在训练集中的最后 210 条记录
        history_df = train_df.groupby('股票代码').tail(VOL_WINDOW)
        
        # 拼接历史数据和测试数据
        df = pd.concat([history_df, test_df], axis=0)
        # 去重，防止训练集末尾和测试集开头有重合
        df = df.drop_duplicates(subset=['股票代码', '日期']).sort_values(['股票代码', '日期'])
        print(f">>> [Test] 历史数据拼接完成，总记录数: {len(df)}")
    else:
        print(">>> [Warning] 未找到 train.csv，将尝试仅使用 test.csv (可能会导致数据不足报错)")
        df = test_df
    
    cols_to_convert = list(set(FEATURES + ['涨跌幅'])) 
    for col in cols_to_convert:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # 修复：fillna(method='ffill') 在 pandas 2.x+ 中已弃用，改用 ffill()
    df = df.ffill().fillna(0)
    
    print(">>> [Test] 提取最新测试特征 (无未来标签)...")
    
    # 加载训练时保存的 scaler
    scaler_path = '../model/scaler.pkl'
    if os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print(">>> [Test] 已加载训练集 scaler")
    else:
        raise FileNotFoundError(f"找不到 scaler 文件: {scaler_path}，请先运行训练脚本！")
    
    # 传入训练集 scaler 进行 transform（不 fit）
    X_test, info_df = preprocess_test_data(df, scaler)
    print(f">>> [Test] X_test 的形状为: {X_test.shape}")
    if len(X_test) == 0:
        raise ValueError("X_test 为空！测试集 test.csv 中的股票历史数据均不足 32 天 (SEQ_LEN)。\n"
                         "请将历史数据（如 train.csv 的最后一段）与 test.csv 拼接后再送入模型测试！")
                         
    X_test = X_test.astype('float32')
    
    # ==========================================
    # 阶段一：加载 GRU 提取特征
    # ==========================================
    print("\n>>> [Test] 加载 GRU 模型提取特征...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, 
                         num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, 
                         dropout=GRU_DROPOUT).to(device)
    gru_model.load_state_dict(torch.load('../model/gru_model.pth'))
    gru_model.eval()
    
    gru_features_list = []

    # 2. 分批次推理防 OOM
    with torch.no_grad():
        for i in range(0, len(X_test), GRU_BATCH_SIZE):
            batch_x = torch.FloatTensor(X_test[i : i + GRU_BATCH_SIZE]).to(device)
            batch_preds = gru_model(batch_x).cpu().numpy()
            gru_features_list.append(batch_preds)
            
    gru_features = np.concatenate(gru_features_list, axis=0)
    
    for idx, t_col in enumerate(['gru_pred_收盘', 'gru_pred_换手率', 'gru_pred_涨跌幅']):
        info_df[t_col] = gru_features[:, idx]
        
    # ==========================================
    # 阶段二：加载 XGBoost 进行预测
    # ==========================================
    print("\n>>> [Test] 加载 XGBoost 模型进行收益预测...")
    with open('../model/xgb_models.pkl', 'rb') as f:
        xgb_models = pickle.load(f)
        
    # 使用训练集的分位数阈值进行波动率分组
    vol_quantiles_path = '../model/vol_quantiles.pkl'
    if os.path.exists(vol_quantiles_path):
        with open(vol_quantiles_path, 'rb') as f:
            vol_bins = pickle.load(f)
        info_df['vol_group'] = assign_vol_group(info_df['volatility_210d'], vol_bins)
        print(">>> [Test] 使用训练集分位数阈值进行波动率分组")
    else:
        # 兜底：使用测试集自身分组
        print(">>> [Warning] 未找到 vol_quantiles.pkl，使用测试集自身分组")
        info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, 
                                        labels=['低', '中', '高'], duplicates='drop')
    
    xgb_features = [f"orig_{f}" for f in FEATURES] + ['gru_pred_收盘', 'gru_pred_换手率', 'gru_pred_涨跌幅']
    
    info_df['xgb_pred_pct_chg'] = 0.0
    for group in ['低', '中', '高']:
        if group not in xgb_models:
            print(f"  ⚠️ 警告: 模型中没有 '{group}' 波动率组，跳过")
            continue
        group_df = info_df[info_df['vol_group'] == group]
        if len(group_df) == 0: continue
            
        X_xgb = group_df[xgb_features].values
        model = xgb_models[group]
        info_df.loc[group_df.index, 'xgb_pred_pct_chg'] = model.predict(X_xgb)
        
    # ==========================================
    # 阶段三：输出规范的 result.csv
    # ==========================================
    # 按预测收益率降序排序，选前 5 只
    latest_df = info_df.sort_values(by='xgb_pred_pct_chg', ascending=False)
    top_5 = latest_df.head(5)
    
    # 按赛题要求格式化输出
    top_5.loc[top_5['xgb_pred_pct_chg'] < 0, 'xgb_pred_pct_chg'] = 0.0001 
    weight_sum = top_5['xgb_pred_pct_chg'].sum()
    
    if weight_sum > 0:
        top_5['weight'] = top_5['xgb_pred_pct_chg'] / weight_sum
    else:
        top_5['weight'] = 0.2 # 兜底策略

    result_df = pd.DataFrame({
        'stock_id': top_5['股票代码'].apply(lambda x: f"{int(x):06d}"), 
        'weight': top_5['weight'].round(4)  # 保留4位小数
    })
    
    print("\n>>> 预测投资组合：")
    print(result_df)
    
    # 检查并创建 output 目录
    os.makedirs('../output', exist_ok=True)
    # 结果写入挂载的 output 文件夹，满足评测系统抓取要求
    output_path = '../output/result.csv'
    result_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n>>> [Test] 已生成符合赛题要求的 {output_path} 文件！")

if __name__ == "__main__":
    test_data_path = "./data/test.csv"  
    test_pipeline(test_data_path)
