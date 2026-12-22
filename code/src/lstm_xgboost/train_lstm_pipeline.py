import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')

from config_rank import *
from model import StockLSTM  # 引用之前写好的 LSTM 模型
from utils_lstm import TimeSeriesDataset, preprocess_data_lstm
from set_seed import set_global_seed

set_global_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_pipeline(csv_path):
    print(">>> [Train] 读取与预处理数据...")
    # 🔒 全局数据清洗:替换infinity并用前向填充处理NaN(修复弃用语法)
    df = pd.read_csv(csv_path).replace([np.inf, -np.inf], np.nan)
    df = df.ffill().fillna(0)  # 使用新语法替代 fillna(method='ffill')
    
    # 获取拆分后的数据：X_lstm 只包含个股技术面，info_df 包含了宏观面和标签
    X_lstm, y_lstm, info_df, group_sizes = preprocess_data_lstm(df)
    
    # 简化的 8:2 顺序切分（保留你原本的 Purged Walk-Forward 更好，此处作演示）
    train_size = int(len(X_lstm) * 0.8)
    X_train, y_train = X_lstm[:train_size], y_lstm[:train_size]
    X_val, y_val = X_lstm[train_size:], y_lstm[train_size:]
    
    train_loader = DataLoader(TimeSeriesDataset(X_train, y_train), batch_size=256, shuffle=True)
    val_loader = DataLoader(TimeSeriesDataset(X_val, y_val), batch_size=256, shuffle=False)
    
    # ==========================================
    # 阶段一：LSTM 时序特征提取器训练
    # ==========================================
    print("\n>>> [阶段一] 开始训练 LSTM 提取单股特征...")
    lstm_model = StockLSTM(input_dim=X_lstm.shape[2], hidden_dim=96, num_layers=2).to(device)
    criterion = nn.HuberLoss() # 对金融噪声更鲁棒的损失函数
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.001, weight_decay=1e-4)
    
    best_loss = float('inf')
    best_state = lstm_model.state_dict().copy()
    for epoch in range(20):
        lstm_model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            preds = lstm_model(batch_x.to(device))
            loss = criterion(preds, batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            
        # 验证逻辑 (省略部分打印)
        lstm_model.eval()
        val_loss = sum(criterion(lstm_model(bx.to(device)), by.to(device)).item() for bx, by in val_loader)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = lstm_model.state_dict().copy()
            
    lstm_model.load_state_dict(best_state)
    
    # 全量前向传播，提取时序预期分值
    print("\n>>> 正在为全量样本生成 LSTM 时序动量因子...")
    lstm_model.eval()
    lstm_preds = []
    with torch.no_grad():
        for i in range(0, len(X_lstm), 512):
            bx = torch.FloatTensor(X_lstm[i:i+512]).to(device)
            lstm_preds.append(lstm_model(bx).cpu().numpy())
    
    info_df['lstm_temporal_score'] = np.concatenate(lstm_preds).flatten()
    
    # ==========================================
    # 阶段二：XGBoost 截面排序融合宏观特征
    # ==========================================
    print("\n>>> [阶段二] 引入港股/北向等宏观特征，进行 LTR 排序...")
    
    # 融合特征构建：LSTM时序分 + 长期波动率 + 宏观/外部特征
    macro_cols = [f"macro_{f}" for f in MACRO_FEATURES]
    xgb_features = ['lstm_temporal_score', 'volatility_210d'] + macro_cols
    
    # 必须保证同一天的股票排在一起
    info_df = info_df.sort_values('日期').reset_index(drop=True)
    X_xgb = info_df[xgb_features].values
    y_xgb = info_df['target_rank'].values # 横截面0-1排名
    group_counts = info_df.groupby('日期').size().values
    
    dtrain = xgb.DMatrix(X_xgb, label=y_xgb)
    dtrain.set_group(group_counts)
    
    params = XGB_PARAMS.copy()
    params.update({'objective': 'rank:pairwise', 'eval_metric': 'ndcg@5', 'tree_method': 'hist'})
    
    xgb_ranker = xgb.train(params, dtrain, num_boost_round=150)
    
    # 保存双阶段模型
    os.makedirs('./model_rank', exist_ok=True)
    torch.save(lstm_model.state_dict(), './model_rank/lstm_model.pth')
    with open('./model_rank/xgb_ranker.pkl', 'wb') as f:
        pickle.dump(xgb_ranker, f)
        
    print(">>> 训练完成！双阶段模型均已保存。")

if __name__ == "__main__":
    train_pipeline("./data/train_expanded_with_hk.csv")