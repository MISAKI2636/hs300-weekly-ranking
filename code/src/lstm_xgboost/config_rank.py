# ==========================================
# 【V3 Rank 版本】配置文件
# ==========================================
# 本配置文件用于 Learning-to-Rank 模型训练
# 关键改动：XGBoost 使用 rank:ndcg 目标函数

# ==========================================
# 特征与目标设定（V4优化版）
# ==========================================
LSTM_FEATURES = [
    '涨跌幅', 'K_Entity', 'Vol_Ratio_20d', 'Bias_5d', 'Bias_20d', 
    'Return_5d', 'RSI_14', 'Vol_20d_pct', 'MACD_norm', '换手率',
    'Price_Vol_Divergence', 'BB_Squeeze', 'MFI_14', 'Vol_Skew', 'Momentum_Accel'
]

MACRO_FEATURES = [
    '北向总成交额', '北向总占比', 
    'HK_Return', 'HK_Turnover', 'AH_Price_Ratio'
]

FEATURES = LSTM_FEATURES + MACRO_FEATURES
# GRU 改为预测收益率指标（去噪，避免预测绝对值）
TARGET_GRU = ['涨跌幅']  # 简化为单一收益率目标，减少噪声

# ==========================================
# 序列与窗口设定
# ==========================================
SEQ_LEN = 32          # GRU 时间步长 (近32天)
VOL_WINDOW = 210      # 波动率计算窗口 (中长期210天)

# ==========================================
# GRU 模型参数（V4轻量化优化）
# ==========================================
GRU_INPUT_DIM = len(FEATURES)
GRU_HIDDEN_DIM = 96   # ✅ 从256降到96（约6倍输入维度）
GRU_NUM_LAYERS = 2    # ✅ 从3降到2
GRU_OUTPUT_DIM = 1    # 只预测涨跌幅
GRU_DROPOUT = 0.5     # ✅ 从0.4提升到0.5，加强正则化
GRU_EPOCHS = 30       # 增加epoch，配合early stopping
GRU_LR = 0.0005       # 学习率
GRU_BATCH_SIZE = 256

# ==========================================
# XGBoost Learning-to-Rank 参数【V4优化版】
# ==========================================
XGB_PARAMS = {
    'objective': 'rank:pairwise',  # 排名目标，支持浮点标签
    'eval_metric': 'ndcg@5',       # 评估指标：NDCG@5
    'max_depth': 4,                # ✅ 从6降到4，减少过拟合
    'learning_rate': 0.01,         # ✅ 从0.05降到0.01，更保守的学习
    'min_child_weight': 3,         # ✅ 新增：增加叶子最小样本数
    'subsample': 0.7,              # ✅ 从0.8降到0.7，减少过拟合
    'colsample_bytree': 0.7,       # ✅ 从0.8降到0.7
    'n_estimators': 200,           # ✅ 从100增到200，配合低学习率
    'reg_alpha': 0.1,              # ✅ 新增：L1正则化
    'reg_lambda': 1.0,             # ✅ 新增：L2正则化
    'tree_method': 'hist',         # 提升训练速度
    'device': 'cuda'               # 使用 GPU
}

# ==========================================
# Rank 特定配置
# ==========================================
RANK_GROUP_BY = '日期'  # 按日期分组进行排名（同一天的股票互相比较）

# 样本权重参数（保留，用于细粒度控制）
ALPHA = 2.0     # 控制权重变化率
GAMMA = 3.0     # 控制权重差异分界位置