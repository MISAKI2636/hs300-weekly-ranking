import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import warnings
import os
warnings.filterwarnings('ignore')

from config import *
from model import StockGRU, StockLSTM  # 引入新增的 StockLSTM
from utils import TimeSeriesDataset, preprocess_data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> [Train] 当前使用的设备: {device}")

# ==========================================
# 第二阶段专用的 Dataset 和 加权 Loss
# ==========================================
class StageTwoDataset(Dataset):
    def __init__(self, x_seq, x_gru, y, w):
        self.x_seq = x_seq
        self.x_gru = x_gru
        self.y = y
        self.w = w
        
    def __len__(self):
        return len(self.y)
        
    def __getitem__(self, idx):
        return self.x_seq[idx], self.x_gru[idx], self.y[idx], self.w[idx]

class WeightedMSELoss(nn.Module):
    """自定义损失函数：放大极端涨跌幅的影响"""
    def forward(self, pred, target, weight):
        loss = weight * (pred.squeeze() - target.squeeze())**2
        return loss.mean()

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
    # 阶段一：GRU 模型训练
    # ==========================================
    print("\n>>> [Train] 开始训练阶段一：GRU 模型...")
    gru_model = StockGRU(input_dim=GRU_INPUT_DIM, hidden_dim=GRU_HIDDEN_DIM, 
                         num_layers=GRU_NUM_LAYERS, output_dim=GRU_OUTPUT_DIM, 
                         dropout=GRU_DROPOUT).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(gru_model.parameters(), lr=GRU_LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.7)
    
    dataset = TimeSeriesDataset(X, y_gru)
    dataloader = DataLoader(dataset, 
                            batch_size=GRU_BATCH_SIZE, 
                            shuffle=True,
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
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if (epoch+1) % 5 == 0:
            print(f"GRU Epoch [{epoch+1}/{GRU_EPOCHS}], Loss: {epoch_loss/len(dataloader):.4f}")
            
    # 获取 GRU 特征 (分批推理，防止显存溢出)
    print("\n>>> [Train] 正在提取 GRU 阶段特征...")
    gru_model.eval()
    gru_features_list = []
    infer_batch_size = GRU_BATCH_SIZE 
    
    with torch.no_grad():
        for i in range(0, len(X), infer_batch_size):
            batch_x = torch.FloatTensor(X[i : i + infer_batch_size]).to(device)
            batch_preds = gru_model(batch_x).cpu().numpy()
            gru_features_list.append(batch_preds)
            
    gru_features = np.concatenate(gru_features_list, axis=0)

    # 保存需要的基础数据以便第二阶段索引
    info_df['target_pct_chg'] = y_xgb
    info_df['group_idx'] = np.arange(len(info_df)) 
    
    # ==========================================
    # 阶段二：LSTM 波动率分组与训练
    # ==========================================
    print("\n>>> [Train] 开始训练阶段二：LSTM 分组融合回归...")
    info_df['vol_group'] = pd.qcut(info_df['volatility_210d'], q=3, labels=['低', '中', '高'], duplicates='drop')
    
    lstm_models = {}
    stage2_criterion = WeightedMSELoss()
    
    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group]
        indices = group_df['group_idx'].values
        if len(indices) == 0: continue
            
        # 根据索引切分第二阶段需要的数据
        X_seq_group = X[indices]
        X_gru_group = gru_features[indices]
        y_target_group = group_df['target_pct_chg'].values
        
        # 计算第二阶段特供权重
        weights = 1.0 / (1.0 + np.exp(-ALPHA * (np.abs(y_target_group) - GAMMA)))
        
        # 构建当前分组的 Dataset 与 DataLoader
        dataset_group = StageTwoDataset(
            torch.FloatTensor(X_seq_group),
            torch.FloatTensor(X_gru_group),
            torch.FloatTensor(y_target_group),
            torch.FloatTensor(weights)
        )
        dataloader_group = DataLoader(dataset_group, batch_size=GRU_BATCH_SIZE, shuffle=True)
        
        # 初始化该分组的 LSTM (参数可以在 config 中定义，如 LSTM_HIDDEN_DIM=128)
        model_group = StockLSTM(seq_input_dim=GRU_INPUT_DIM, gru_feature_dim=GRU_OUTPUT_DIM).to(device)
        optimizer_group = torch.optim.Adam(model_group.parameters(), lr=1e-3)
        
        model_group.train()
        print(f"\n--- 开始训练 [{group}波动率组] LSTM 模型, 样本数: {len(group_df)} ---")
        
        # 假设第二阶段训练 10 轮，可以提取到 config 成为 LSTM_EPOCHS
        epochs_stage2 = 10 
        for epoch in range(epochs_stage2):
            epoch_loss = 0
            for b_seq, b_gru, b_y, b_w in dataloader_group:
                b_seq, b_gru, b_y, b_w = b_seq.to(device), b_gru.to(device), b_y.to(device), b_w.to(device)

                optimizer_group.zero_grad()
                preds = model_group(b_seq, b_gru)
                loss = stage2_criterion(preds, b_y, b_w)
                loss.backward()
                optimizer_group.step()
                epoch_loss += loss.item()

            if (epoch+1) % 2 == 0 or epoch == epochs_stage2 - 1:
                print(f"[{group}波动率组] Epoch [{epoch+1}/{epochs_stage2}], Weighted Loss: {epoch_loss/len(dataloader_group):.6f}")

        lstm_models[group] = model_group
        
    # ==========================================
    # 阶段三：模型持久化保存 (存入 ./model/)
    # ==========================================
    print("\n>>> [Train] 保存模型...")
    os.makedirs('./model', exist_ok=True)
    
    # 保存 GRU 参数
    torch.save(gru_model.state_dict(), './model/gru_model.pth')
    
    # 分别保存 3 个分组的 LSTM 模型参数
    group_name_map = {'低': 'low', '中': 'mid', '高': 'high'}
    for group in ['低', '中', '高']:
        if group in lstm_models:
            g_name = group_name_map[group]
            torch.save(lstm_models[group].state_dict(), f'./model/lstm_model_{g_name}.pth')
        
    print(">>> [Train] 训练完成，模型已存入 ./model/ 目录！")

if __name__ == "__main__":
    train_data_path = "./data/train.csv"  
    train_pipeline(train_data_path)