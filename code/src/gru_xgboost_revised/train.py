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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> [Train] 当前使用的设备: {device}")

gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, dropout=GRU_DROPOUT).to(device)

def train_pipeline(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到训练数据文件: {csv_path}")

    print(">>> [Train] 读取训练数据...")
    df = pd.read_csv(csv_path)
    
    cols_to_convert = list(set(FEATURES + TARGET_GRU + ['涨跌幅'])) 
    for col in cols_to_convert:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    df = df.fillna(method='ffill').fillna(0)
    
    print(">>> [Train] 数据预处理...")
    X, y_gru, y_xgb, info_df = preprocess_data(df)
    X = X.astype('float32')
    y_gru = y_gru.astype('float32')
    y_xgb = y_xgb.astype('float32')
    
    # ==========================================
    # 阶段一：GRU 模型训练（添加 Early Stopping 和 L2 正则化）
    # ==========================================
    print("\n>>> [Train] 开始训练阶段一：GRU 模型...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> [Train] 当前使用的设备: {device}")

    gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, 
                         num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, 
                         dropout=GRU_DROPOUT).to(device)
    criterion = nn.MSELoss()
    # 添加 L2 正则化（weight_decay）
    optimizer = torch.optim.Adam(gru_model.parameters(), lr=GRU_LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    dataset = TimeSeriesDataset(X, y_gru)
    
    # 划分训练集和验证集（80/20）
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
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
    
    # Early Stopping 参数
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    best_model_state = None
    
    gru_model.train()
    for epoch in range(GRU_EPOCHS):
        # 训练阶段
        train_loss = 0
        gru_model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = gru_model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            
            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(gru_model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证阶段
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
        
        # 学习率调度
        scheduler.step(avg_val_loss)
        
        # Early Stopping 检查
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
    
    # 恢复最佳模型
    if best_model_state is not None:
        gru_model.load_state_dict(best_model_state)
        print(f"已恢复最佳模型（验证集损失: {best_val_loss:.4f}）")
            
    # 获取 GRU 特征 (分批推理，防止显存溢出)
    print("\n>>> [Train] 正在提取 GRU 阶段特征...")
    gru_model.eval()
    
    gru_features_list = []
    
    # 借用之前的 batch size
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

    # 现在 GRU 只输出 1 维（涨跌幅预测）
    info_df['gru_pred_pct_chg'] = gru_features.flatten()
    info_df['target_pct_chg'] = y_xgb
    
    # ==========================================
    # 阶段二：XGBoost 波动率分组与训练
    # ==========================================
    print("\n>>> [Train] 开始训练阶段二：XGBoost 分组回归...")
    info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, labels=['低', '中', '高'], duplicates='drop')
    
    xgb_models = {}
    xgb_features = [f"orig_{f}" for f in FEATURES] + ['gru_pred_pct_chg']
    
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
    os.makedirs('./model', exist_ok=True)
    
    # 保存 GRU 参数
    torch.save(gru_model.state_dict(), './model/gru_model.pth')
    # 保存 XGBoost 字典
    with open('./model/xgb_models.pkl', 'wb') as f:
        pickle.dump(xgb_models, f)
        
    print(">>> [Train] 训练完成，模型已存入 ../model/ 目录！")

if __name__ == "__main__":
    train_data_path = "./data/train_expanded_with_both.csv"  
    train_pipeline(train_data_path)