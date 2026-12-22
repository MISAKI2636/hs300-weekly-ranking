# ==========================================
# 特征与目标设定（V4优化版）
# ==========================================
FEATURES = [
    # 原有10个核心特征
    '涨跌幅', 
    'K_Entity', 
    'Vol_Ratio_20d', 
    'Bias_5d', 
    'Bias_20d', 
    'Return_5d', 
    'RSI_14', 
    'Vol_20d_pct', 
    'MACD_norm', 
    '换手率',
    # V4新增5个高价值因子
    'Price_Vol_Divergence',
    'BB_Squeeze',
    'MFI_14',
    'Vol_Skew',
    'Momentum_Accel',
    # 外部数据（如果可用）
    '北向总成交额',
    '北向总占比',
    'HK_Return',
    'HK_Turnover',
    'AH_Price_Ratio'
]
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
# XGBoost 模型与权重参数（V4优化版）
# ==========================================
XGB_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 4,            # ✅ 从6降到4
    'learning_rate': 0.01,     # ✅ 从0.05降到0.01
    'min_child_weight': 3,     # ✅ 新增
    'subsample': 0.7,          # ✅ 从0.8降到0.7
    'colsample_bytree': 0.7,   # ✅ 从0.8降到0.7
    'n_estimators': 200,       # ✅ 从100增到200
    'reg_alpha': 0.1,          # ✅ 新增：L1正则化
    'reg_lambda': 1.0,         # ✅ 新增：L2正则化
    'tree_method': 'hist',     # 提升训练速度
    'device': 'cuda'
}

ALPHA = 2.0     # 控制权重变化率 (面向极端情形优化)
GAMMA = 3.0     # 控制权重差异分界位置