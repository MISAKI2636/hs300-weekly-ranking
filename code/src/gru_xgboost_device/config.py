# ==========================================
# 特征与目标设定
# ==========================================
BASE_FEATURES = ['开盘', '收盘', '最高', '最低', '成交量', '成交额','振幅','涨跌额', '换手率', '涨跌幅']

TECHNICAL_FEATURES = [
    'Bias_5d', 'Bias_20d', 'Vol_Ratio_20d', 'K_Entity',
    'Return_5d', 'RSI_14', 'Vol_20d_pct', 'MACD_norm',
]

# Set True to use the expanded technical-indicator feature set.
# Keep False for the HS300 raw-market-data GRU/XGBoost comparison run.
USE_TECHNICAL_FEATURES = False
FEATURES = BASE_FEATURES + TECHNICAL_FEATURES if USE_TECHNICAL_FEATURES else BASE_FEATURES

# 与比赛评分口径一致：T+1 开盘买入，T+5 开盘卖出的 5 日收益率。
TARGET_GRU = ['target_5d_return']
GRU_PRED_FEATURE = 'gru_pred_5d_return'

# ==========================================
# 序列与窗口设定
# ==========================================
SEQ_LEN = 32          # GRU 时间步长 (近32天)
VOL_WINDOW = 210      # 波动率计算窗口 (中长期210天)

# ==========================================
# GRU 模型参数（降低复杂度，增强正则化）
# ==========================================
GRU_INPUT_DIM = len(FEATURES)
GRU_HIDDEN_DIM = 256  # 控制模型容量，配合 dropout 和时间切分验证
GRU_NUM_LAYERS = 3    # GRU 堆叠层数
GRU_OUTPUT_DIM = len(TARGET_GRU)
GRU_DROPOUT = 0.4     # 从0.2提高到0.4，加强正则化
GRU_EPOCHS = 30       # 增加epoch，配合early stopping
GRU_LR = 0.0005       # 略微提高学习率
GRU_BATCH_SIZE = 256
VAL_RATIO = 0.2

# ==========================================
# 设备选择
# ==========================================
# 训练要求使用 CUDA 独显；如果 CUDA 不可用则直接报错，避免误跑到集显/CPU。
TRAIN_REQUIRE_CUDA = True
# 预测保持 CPU 兜底，方便无 GPU 的评测容器也能生成 result.csv。
PREDICT_REQUIRE_CUDA = False
# 如需手动指定独显编号，填 0/1/...；None 表示自动选择显存最大的 CUDA 设备。
CUDA_DEVICE_INDEX = None
MIN_CUDA_MEMORY_GB = 4.0

# ==========================================
# XGBoost 模型与权重参数
# ==========================================
XGB_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 6,            # 最大树深度
    'learning_rate': 0.05,     # 学习率
    'subsample': 0.8,          # 样本采样
    'colsample_bytree': 0.8,   # 特征采样
    'n_estimators': 300,
    'tree_method': 'hist',     # 提升训练速度
    'device': 'cpu',
}

# 用训练段分位数裁剪极端复权/异常标签，降低少数跳变样本对 MSE 回归的牵引。
TARGET_CLIP_QUANTILES = (0.005, 0.995)

# XGBoost 先在时间验证集上早停，再用最佳树数回到全量历史训练最终模型。
XGB_EARLY_STOPPING_ROUNDS = 30

# 样本权重按正收益尾部分位缩放，保持在真实收益率的小数尺度上。
XGB_POSITIVE_WEIGHT_QUANTILE = 0.9
XGB_POSITIVE_WEIGHT_STRENGTH = 2.0

# ==========================================
# 组合权重策略
# ==========================================
PORTFOLIO_MAX_STOCKS = 5
# top1: 单票满仓；equal_weight_topn: TopN 等权；
# proportional_positive: 正收益 TopN 按预测值归一；
# capped_proportional_positive: 按预测值归一后限制单票权重；
# dynamic_softmax_positive: 按预测收益强弱动态 softmax 分配，再做单票上限约束。
PORTFOLIO_WEIGHT_MODE = 'dynamic_softmax_positive'
PORTFOLIO_MAX_WEIGHT = 0.5
PORTFOLIO_MIN_PRED_RETURN = 0.0
PORTFOLIO_SCORE_TEMPERATURE = None  # None 表示按本次候选分数波动自动估计温度
PORTFOLIO_WEIGHT_DECIMALS = 6

# 基于验证期预测分布做仓位控制：强信号满仓，中等信号半仓，弱信号空仓。
PORTFOLIO_USE_VALIDATION_EXPOSURE_FILTER = True
PORTFOLIO_FULL_EXPOSURE = 1.0
PORTFOLIO_REDUCED_EXPOSURE = 0.5
PORTFOLIO_EMPTY_EXPOSURE = 0.0
PORTFOLIO_ALLOW_EMPTY_PORTFOLIO = False
PORTFOLIO_CASH_FALLBACK_EXPOSURE = 0.5
PORTFOLIO_FULL_SIGNAL_QUANTILE = 0.65
PORTFOLIO_REDUCED_SIGNAL_QUANTILE = 0.40
PORTFOLIO_EXPOSURE_SIGNAL_COLUMNS = ['top5_avg_score', 'top_score']
PORTFOLIO_EXPOSURE_FULL_QUANTILE_GRID = [0.0, 0.20, 0.35, 0.50, 0.65, 0.80]
PORTFOLIO_EXPOSURE_REDUCED_QUANTILE_GRID = [0.0, 0.15, 0.30, 0.45, 0.60]
PORTFOLIO_CALIBRATION_MIN_AVG_EXPOSURE = 0.45
PORTFOLIO_CALIBRATION_MIN_ACTIVE_RATE = 0.40
PORTFOLIO_CALIBRATION_STD_PENALTY = 0.5
PORTFOLIO_CALIBRATION_DOWNSIDE_WEIGHT = 0.10
PORTFOLIO_CALIBRATION_WIN_RATE_WEIGHT = 0.005

# 验证集周级回测：每隔 5 个交易日取一次预测锚点，避免 5 日收益窗口大量重叠。
WEEKLY_BACKTEST_STEP_DAYS = 5
WEEKLY_BACKTEST_ANCHOR_MODE = 'calendar_week_first'
VALIDATION_EMBARGO_DAYS = 5

# ==========================================
# 路径与持久化文件名
# ==========================================
DATA_DIR = './data'
MODEL_DIR = './model'
OUTPUT_DIR = './output'
TRAIN_FILE = 'train.csv'
TEST_FILE = 'test.csv'
GRU_MODEL_FILE = 'gru_model.pth'
XGB_MODEL_FILE = 'xgb_models.pkl'
SCALER_FILE = 'scaler.pkl'
METADATA_FILE = 'train_metadata.pkl'
