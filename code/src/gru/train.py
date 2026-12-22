import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import warnings
import os
from tqdm import tqdm
warnings.filterwarnings('ignore')

from config import *
from model import ImprovedStockGRU
from utils import TimeSeriesDataset, preprocess_data

def train_pipeline(csv_path):
    """
    简化的单阶段训练流程
    
    核心改进：
    1. 直接训练预测5日收益率的模型
    2. 使用更强的正则化防止过拟合
    3. 添加早停机制
    4. 添加学习率调度
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到训练数据文件: {csv_path}")

    print("=" * 80)
    print("开始训练 - 改进的GRU模型（预测T+1到T+5开盘价收益率）")
    print("=" * 80)
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n>>> [设备] {device}")
    if torch.cuda.is_available():
        print(f">>> [显卡] {torch.cuda.get_device_name(0)}")
    
    # 读取数据
    print(f"\n>>> [数据] 读取训练数据: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    
    # 数据类型转换和清洗
    cols_to_convert = list(set(FEATURES + ['涨跌幅', '开盘']))
    for col in cols_to_convert:
        if col in df.columns and col not in ['股票代码', '日期']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    print(f">>> [数据] 原始数据形状: {df.shape}")
    print(f">>> [数据] 特征列: {FEATURES}")
    
    # 数据预处理（构建正确的Label）
    print(f"\n>>> [预处理] 构建时序样本和T+1到T+5的forward return标签...")
    X, y, info_df = preprocess_data(df, is_train=True)
    
    X = X.astype('float32')
    y = y.astype('float32').reshape(-1, 1)  # 确保是 (n_samples, 1) 形状
    
    print(f">>> [预处理] X形状: {X.shape}, y形状: {y.shape}")
    print(f">>> [统计] 目标收益率 - 均值: {y.mean():.4f}, 标准差: {y.std():.4f}")
    print(f">>> [统计] 目标收益率 - 最小: {y.min():.4f}, 最大: {y.max():.4f}")
    
    # 划分训练集和验证集（80/20分割）
    n_train = int(len(X) * 0.8)
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    
    print(f"\n>>> [划分] 训练集: {len(X_train)} 样本")
    print(f">>> [划分] 验证集: {len(X_val)} 样本")
    
    # 创建数据集和数据加载器
    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=GRU_BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=GRU_BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 初始化模型
    print(f"\n>>> [模型] 初始化ImprovedStockGRU")
    print(f"    输入维度: {GRU_INPUT_DIM}")
    print(f"    隐藏维度: {GRU_HIDDEN_DIM}")
    print(f"    层数: {GRU_NUM_LAYERS}")
    print(f"    Dropout: {GRU_DROPOUT}")
    
    model = ImprovedStockGRU(
        input_dim=GRU_INPUT_DIM,
        hidden_dim=GRU_HIDDEN_DIM,
        num_layers=GRU_NUM_LAYERS,
        dropout=GRU_DROPOUT
    ).to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f">>> [模型] 总参数量: {total_params:,}")
    print(f">>> [模型] 可训练参数: {trainable_params:,}")
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=GRU_LR, weight_decay=1e-5)
    
    # 学习率调度器：ReduceLROnPlateau
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # 早停机制
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    # 训练循环
    print(f"\n>>> [训练] 开始训练，共 {GRU_EPOCHS} 轮")
    print("=" * 80)
    
    for epoch in range(GRU_EPOCHS):
        # 训练阶段
        model.train()
        train_loss = 0
        train_batches = 0
        
        for batch_x, batch_y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{GRU_EPOCHS}"):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        avg_train_loss = train_loss / train_batches
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_batches = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        
        # 更新学习率
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # 打印训练信息
        print(f"Epoch [{epoch+1}/{GRU_EPOCHS}] - "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"LR: {current_lr:.6f}")
        
        # 早停检查
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            # 保存最佳模型
            os.makedirs('./model', exist_ok=True)
            torch.save(model.state_dict(), './model/best_model.pth')
            print(f"    ✓ 保存最佳模型 (Val Loss: {best_val_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n>>> [早停] 验证损失连续{patience}轮未改善，停止训练")
                break
    
    # 加载最佳模型
    model.load_state_dict(torch.load('./model/best_model.pth'))
    
    # 保存最终模型（兼容旧命名）
    torch.save(model.state_dict(), './model/gru_model.pth')
    
    print("\n" + "=" * 80)
    print(f">>> [完成] 训练完成！")
    print(f">>> [完成] 最佳验证损失: {best_val_loss:.6f}")
    print(f">>> [完成] 模型已保存至 ./model/gru_model.pth")
    print("=" * 80)
    
    # 在验证集上进行最终评估
    print(f"\n>>> [评估] 在验证集上进行最终评估...")
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            preds = model(batch_x).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(batch_y.numpy())
    
    all_preds = np.concatenate(all_preds, axis=0).flatten()
    all_targets = np.concatenate(all_targets, axis=0).flatten()
    
    # 计算评估指标
    mse = np.mean((all_preds - all_targets) ** 2)
    mae = np.mean(np.abs(all_preds - all_targets))
    
    # 计算方向准确率（预测收益率的正负号是否正确）
    direction_acc = np.mean((all_preds > 0) == (all_targets > 0))
    
    print(f">>> [评估] MSE: {mse:.6f}")
    print(f">>> [评估] MAE: {mae:.6f}")
    print(f">>> [评估] 方向准确率: {direction_acc:.4f}")
    
    # 分析预测分布
    print(f"\n>>> [分析] 预测收益率分布:")
    print(f"    均值: {all_preds.mean():.4f}")
    print(f"    标准差: {all_preds.std():.4f}")
    print(f"    最小值: {all_preds.min():.4f}")
    print(f"    最大值: {all_preds.max():.4f}")
    
    return model

if __name__ == "__main__":
    train_data_path = "./data/train_expanded.csv"
    train_pipeline(train_data_path)