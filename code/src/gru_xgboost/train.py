import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb
import warnings
import os
import pickle # 用于保存 XGBoost 模型
warnings.filterwarnings('ignore')

from config import *
from model import StockGRU
from utils import TimeSeriesDataset, preprocess_data

def train_pipeline(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到训练数据文件: {csv_path}")

    print(">>> [Train] 读取训练数据...")
    df = pd.read_csv(csv_path)
    
    cols_to_convert = list(set(FEATURES + TARGET_GRU + ['涨跌幅'])) 
    for col in cols_to_convert:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # 修复：fillna(method='ffill') 在 pandas 2.x+ 中已弃用，改用 ffill()
    df = df.ffill().fillna(0)
    
    print(">>> [Train] 数据预处理...")
    # 修复：preprocess_data 现在返回 scaler，用于全局标准化
    X, y_gru, y_xgb, info_df, scaler = preprocess_data(df, fit_scaler=True)
    X = X.astype('float32')
    y_gru = y_gru.astype('float32')
    y_xgb = y_xgb.astype('float32')
    
    # ==========================================
    # 阶段一：GRU 模型训练
    # ==========================================
    print("\n>>> [Train] 开始训练阶段一：GRU 模型...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> [Train] 当前使用的设备: {device}")

    gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, 
                         num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, 
                         dropout=GRU_DROPOUT).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(gru_model.parameters(), lr=GRU_LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.7)
    
    dataset = TimeSeriesDataset(X, y_gru)
    # 修复：时间序列数据不应打乱批次顺序，改为 shuffle=False
    dataloader = DataLoader(dataset, 
                            batch_size=GRU_BATCH_SIZE, 
                            shuffle=False,
                            num_workers=4,
                            pin_memory=True,
                            prefetch_factor=2)
    
    gru_model.train()
    for epoch in range(GRU_EPOCHS):
        epoch_loss = 0
        for batch_x, batch_y in dataloader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = gru_model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            
            # 修复：添加梯度裁剪，防止深层 GRU 梯度爆炸
            torch.nn.utils.clip_grad_norm_(gru_model.parameters(), max_norm=1.0)
            
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if (epoch+1) % 5 == 0:
            print(f"GRU Epoch [{epoch+1}/{GRU_EPOCHS}], Loss: {epoch_loss/len(dataloader):.4f}")
            
    # 获取 GRU 特征 (分批推理，防止显存溢出)
    print("\n>>> [Train] 正在提取 GRU 阶段特征...")
    gru_model.eval()
    
    gru_features_list = []
    
    # 借用之前的 batch size（例如 1024 或 256）
    infer_batch_size = GRU_BATCH_SIZE 
    
    with torch.no_grad():
        for i in range(0, len(X), infer_batch_size):
            # 每次只取一小批数据放入 GPU
            batch_x = torch.FloatTensor(X[i : i + infer_batch_size]).to(device)
            # 计算完毕后立刻把结果放回 CPU，释放显存
            batch_preds = gru_model(batch_x).cpu().numpy()
            gru_features_list.append(batch_preds)
            
    # 将所有批次的结果在 CPU 上拼接起来
    gru_features = np.concatenate(gru_features_list, axis=0)

    for idx, t_col in enumerate(['gru_pred_收盘', 'gru_pred_换手率', 'gru_pred_涨跌幅']):
        info_df[t_col] = gru_features[:, idx]
    info_df['target_pct_chg'] = y_xgb
    
    # ==========================================
    # 阶段二：XGBoost 波动率分组与训练
    # ==========================================
    print("\n>>> [Train] 开始训练阶段二：XGBoost 分组回归...")
    info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, labels=['低', '中', '高'], duplicates='drop')
    
    # 保存波动率分组的分位数阈值，供推理时使用
    vol_bins = info_df['volatility_210d'].quantile([1/3, 2/3]).values
    
    xgb_models = {}
    xgb_features = [f"orig_{f}" for f in FEATURES] + ['gru_pred_收盘', 'gru_pred_换手率', 'gru_pred_涨跌幅']
    
    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group]
        if len(group_df) == 0: continue
            
        X_xgb = group_df[xgb_features].values
        y_xgb_target = group_df['target_pct_chg'].values
        weights = 1.0 / (1.0 + np.exp(-ALPHA * (np.abs(y_xgb_target) - GAMMA)))
        
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_xgb, y_xgb_target, sample_weight=weights)
        xgb_models[group] = model
        print(f"[{group}波动率组] XGBoost 模型训练完毕, 样本数: {len(group_df)}")
        
    # ==========================================
    # 阶段三：模型持久化保存 (存入 ../model/)
    # ==========================================
    print("\n>>> [Train] 保存模型...")
    os.makedirs('../model', exist_ok=True)
    
    # 保存 GRU 参数
    torch.save(gru_model.state_dict(), '../model/gru_model.pth')
    # 保存 XGBoost 字典
    with open('../model/xgb_models.pkl', 'wb') as f:
        pickle.dump(xgb_models, f)
    # 保存 scaler 供推理使用
    with open('../model/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    # 保存波动率分组阈值供推理使用
    with open('../model/vol_quantiles.pkl', 'wb') as f:
        pickle.dump(vol_bins, f)
        
    print(">>> [Train] 训练完成，模型已存入 ../model/ 目录！")

if __name__ == "__main__":
    train_data_path = "./data/train.csv"  
    train_pipeline(train_data_path)
