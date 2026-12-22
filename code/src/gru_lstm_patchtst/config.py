# ==========================================
# 特征与目标设定
# ==========================================
FEATURES = [
    '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '换手率',
    'MA5_Close', 'MA10_Close', 'MA20_Close', 'MA5_Volume',
    'Return_1d', 'Return_5d', 'RSI_14', 'Vol_20d', 
    'MACD', 'MACD_Signal', 'MACD_Hist'
]
TARGET_GRU = ['收盘', '换手率', '涨跌幅']  # GRU的预测目标

# ==========================================
# 序列与窗口设定
# ==========================================
SEQ_LEN = 32          # GRU 时间步长 (近32天)
VOL_WINDOW = 210      # 波动率计算窗口 (中长期210天)

# ==========================================
# GRU 模型参数
# ==========================================
GRU_INPUT_DIM = len(FEATURES)
GRU_HIDDEN_DIM = 300
GRU_NUM_LAYERS = 3
GRU_OUTPUT_DIM = 3
GRU_DROPOUT = 0.2
GRU_EPOCHS = 15
GRU_LR = 0.0001
GRU_BATCH_SIZE = 256

# ==========================================
# XGBoost 模型与权重参数
# ==========================================
XGB_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 5,            # 最大树深度
    'learning_rate': 0.05,     # 学习率
    'subsample': 0.8,          # 样本采样
    'colsample_bytree': 0.8,   # 特征采样
    'n_estimators': 100,
    'tree_method': 'hist',     # 提升训练速度
    'device': 'cuda'
}

ALPHA = 2.0     # 控制权重变化率 (面向极端情形优化)
GAMMA = 3.0     # 控制权重差异分界位置