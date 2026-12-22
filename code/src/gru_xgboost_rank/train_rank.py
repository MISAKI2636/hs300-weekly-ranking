import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb
import warnings
import os
import pickle
warnings.filterwarnings('ignore')

from config_rank import *
from model import StockGRU
from utils_rank import TimeSeriesDataset, preprocess_data_rank
from set_seed import set_global_seed

# ==========================================
# V4优化：固定随机种子确保可复现性
# ==========================================
RANDOM_SEED = 42
set_global_seed(RANDOM_SEED)

def purged_walk_forward_split(info_df, train_ratio=0.8, purge_days=5):
    """
    实现带净化期的前向交叉验证（Purged Walk-Forward CV）
    """
    print(f"\n>>> [Purged Walk-Forward CV] 开始时序切分...")
    
    info_df = info_df.sort_values('日期').reset_index(drop=True)
    unique_dates = sorted(info_df['日期'].unique())
    total_dates = len(unique_dates)
    
    train_date_cutoff_idx = int(total_dates * train_ratio)
    train_cutoff_date = unique_dates[train_date_cutoff_idx - 1]
    
    purge_cutoff_date_idx = min(train_date_cutoff_idx + purge_days, total_dates - 1)
    purge_cutoff_date = unique_dates[purge_cutoff_date_idx]
    
    train_indices = info_df[info_df['日期'] <= train_cutoff_date].index.values
    val_indices = info_df[info_df['日期'] > purge_cutoff_date].index.values
    
    train_dates = info_df.loc[train_indices, '日期'].nunique()
    val_dates = info_df.loc[val_indices, '日期'].nunique()
    purged_dates = purge_cutoff_date_idx - train_date_cutoff_idx + 1
    
    print(f"    总日期数: {total_dates}")
    print(f"    训练集: {len(train_indices)} 样本, 跨越 {train_dates} 个交易日")
    print(f"    净化期: {purged_dates} 个交易日（防止标签重叠）")
    print(f"    验证集: {len(val_indices)} 样本, 跨越 {val_dates} 个交易日")
    print(f"    训练集截止日期: {train_cutoff_date}")
    print(f"    验证集起始日期: {purge_cutoff_date}")
    
    return train_indices, val_indices

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> [Train Rank] 当前使用的设备: {device}")

def train_pipeline_rank(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到训练数据文件: {csv_path}")

    print(">>> [Train Rank] 读取训练数据...")
    df = pd.read_csv(csv_path)
    
    cols_to_convert = list(set(FEATURES + TARGET_GRU + ['涨跌幅'])) 
    for col in cols_to_convert:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    df = df.fillna(method='ffill').fillna(0)
    
    print(">>> [Train Rank] 数据预处理（Rank 版本）...")
    X, y_gru, y_xgb, info_df, group_sizes = preprocess_data_rank(df)
    X = X.astype('float32')
    y_gru = y_gru.astype('float32')
    y_xgb = y_xgb.astype('float32')
    
    # ==========================================
    # 阶段一：GRU 模型训练
    # ==========================================
    print("\n>>> [Train Rank] 开始训练阶段一：GRU 模型...")

    gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, 
                         num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, 
                         dropout=GRU_DROPOUT, use_sigmoid=False).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(gru_model.parameters(), lr=GRU_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # 使用 Purged Walk-Forward CV
    train_indices, val_indices = purged_walk_forward_split(info_df, train_ratio=0.8, purge_days=5)
    
    X_train, y_gru_train = X[train_indices], y_gru[train_indices]
    X_val, y_gru_val = X[val_indices], y_gru[val_indices]
    
    train_dataset = TimeSeriesDataset(X_train, y_gru_train)
    val_dataset = TimeSeriesDataset(X_val, y_gru_val)
    
    train_loader = DataLoader(train_dataset, 
                            batch_size=GRU_BATCH_SIZE, 
                            shuffle=True,
                            num_workers=4,
                            pin_memory=True,
                            prefetch_factor=2)
    
    val_loader = DataLoader(val_dataset,
                           batch_size=GRU_BATCH_SIZE,
                           shuffle=False,
                           num_workers=4,
                           pin_memory=True,
                           prefetch_factor=2)
    
    # Early Stopping
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(GRU_EPOCHS):
        # 训练
        train_loss = 0
        gru_model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = gru_model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru_model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证
        gru_model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                preds = gru_model(batch_x)
                loss = criterion(preds, batch_y)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = gru_model.state_dict().copy()
            print(f"GRU Epoch [{epoch+1}/{GRU_EPOCHS}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f} ✓ (Best)")
        else:
            patience_counter += 1
            print(f"GRU Epoch [{epoch+1}/{GRU_EPOCHS}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f} (Patience: {patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    if best_model_state is not None:
        gru_model.load_state_dict(best_model_state)
        print(f"已恢复最佳模型（验证集损失: {best_val_loss:.4f}）")
            
    # 获取 GRU 特征
    print("\n>>> [Train Rank] 正在提取 GRU 阶段特征...")
    gru_model.eval()
    
    gru_features_list = []
    infer_batch_size = GRU_BATCH_SIZE 
    
    with torch.no_grad():
        for i in range(0, len(X), infer_batch_size):
            batch_x = torch.FloatTensor(X[i : i + infer_batch_size]).to(device)
            batch_preds = gru_model(batch_x).cpu().numpy()
            gru_features_list.append(batch_preds)
            
    gru_features = np.concatenate(gru_features_list, axis=0)
    info_df['gru_pred_pct_chg'] = gru_features.flatten()
    info_df['target_pct_chg'] = y_xgb
    
    # ==========================================
    # 阶段二：XGBoost Learning-to-Rank 训练【核心修改】
    # ==========================================
    print("\n>>> [Train Rank] 开始训练阶段二：XGBoost Learning-to-Rank...")
    info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, labels=['低', '中', '高'], duplicates='drop')
    
    xgb_models = {}
    xgb_features = [f"orig_{f}" for f in FEATURES] + ['gru_pred_pct_chg']
    
    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group].copy()
        if len(group_df) == 0: 
            continue
        
        # 确保按日期排序
        group_df = group_df.sort_values(RANK_GROUP_BY).reset_index(drop=True)
        
        # 提取特征和目标
        X_xgb = group_df[xgb_features].values
        y_xgb_target = group_df['target_pct_chg'].values
        
        # ==========================================
        # 【Rank 核心】计算 group 参数（按日期分组）
        # ==========================================
        # group 参数表示每个查询组的样本数量
        group_counts = group_df.groupby(RANK_GROUP_BY).size().values
        
        print(f"\n[{group}波动率组] Learning-to-Rank 训练:")
        print(f"    总样本数: {len(group_df)}")
        print(f"    查询组数: {len(group_counts)} 个日期")
        print(f"    每组样本数: 最小={group_counts.min()}, 最大={group_counts.max()}, 平均={group_counts.mean():.1f}")
        
        # ==========================================
        # 【Rank 核心】使用 xgb.DMatrix 构建数据，传入 group 参数
        # ==========================================
        dtrain = xgb.DMatrix(X_xgb, label=y_xgb_target)
        dtrain.set_group(group_counts)  # 设置分组信息
        
        # 训练 Learning-to-Rank 模型
        params = XGB_PARAMS.copy()
        params['tree_method'] = 'hist'
        params['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=params.get('n_estimators', 100),
            verbose_eval=False
        )
        
        xgb_models[group] = model
        print(f"[{group}波动率组] XGBoost Rank 模型训练完毕！")
        
    # ==========================================
    # 阶段三：模型持久化保存 (存入 model_rank/)
    # ==========================================
    print("\n>>> [Train Rank] 保存模型...")
    os.makedirs('./model_rank', exist_ok=True)
    
    # 保存 GRU 参数
    torch.save(gru_model.state_dict(), './model_rank/gru_model_rank.pth')
    # 保存 XGBoost 字典
    with open('./model_rank/xgb_models_rank.pkl', 'wb') as f:
        pickle.dump(xgb_models, f)
        
    print(">>> [Train Rank] 训练完成，模型已存入 model_rank/ 目录！")
    print("\n模型文件：")
    print("  - model_rank/gru_model_rank.pth")
    print("  - model_rank/xgb_models_rank.pkl")

if __name__ == "__main__":
    train_data_path = "./data/train_expanded_with_hk.csv"  
    train_pipeline_rank(train_data_path)