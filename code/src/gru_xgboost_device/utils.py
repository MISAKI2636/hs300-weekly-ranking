import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

# 导入配置
from config import FEATURES, TARGET_GRU, SEQ_LEN, VOL_WINDOW

class TimeSeriesDataset(Dataset):
    """PyTorch 时间序列数据集"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def normalize_stock_code(series: pd.Series) -> pd.Series:
    """统一股票代码格式，避免 000001 被读成 1 后无法匹配。"""
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r'\.0$', '', regex=True)
        .str.zfill(6)
    )


def clean_market_data(df: pd.DataFrame, required_features: list[str] | None = None) -> pd.DataFrame:
    """排序、转数值、按股票前向填充，避免不同股票之间串值。"""
    df = df.copy()
    if '股票代码' not in df.columns or '日期' not in df.columns:
        raise ValueError("数据必须包含 '股票代码' 和 '日期' 两列")

    df['股票代码'] = normalize_stock_code(df['股票代码'])
    df['日期'] = pd.to_datetime(df['日期'], errors='coerce')
    if df['日期'].isna().any():
        bad_rows = int(df['日期'].isna().sum())
        raise ValueError(f"数据中存在无法解析的日期，共 {bad_rows} 行")

    df = df.sort_values(by=['股票代码', '日期']).reset_index(drop=True)
    feature_cols = required_features or FEATURES
    for col in feature_cols:
        if col not in df.columns:
            raise ValueError(f"缺少特征列: {col}")
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df[feature_cols] = df.groupby('股票代码', group_keys=False)[feature_cols].ffill()
    df[feature_cols] = df[feature_cols].fillna(0)
    return df


def get_test_start_date(data_dir: str = './data', test_file: str = 'test.csv') -> pd.Timestamp | None:
    test_path = f"{data_dir.rstrip('/')}/{test_file}"
    try:
        test_df = pd.read_csv(test_path, usecols=['日期'])
    except (FileNotFoundError, ValueError):
        return None
    if test_df.empty:
        return None
    test_dates = pd.to_datetime(test_df['日期'], errors='coerce').dropna()
    if test_dates.empty:
        return None
    return test_dates.min().normalize()


def filter_before_date(df: pd.DataFrame, cutoff_date: pd.Timestamp | None) -> pd.DataFrame:
    if cutoff_date is None:
        return df.copy()
    return df[df['日期'] < cutoff_date].copy()


def fit_feature_scaler(df: pd.DataFrame) -> StandardScaler:
    df = clean_market_data(df)
    scaler = StandardScaler()
    scaler.fit(df[FEATURES].values)
    return scaler


def make_volatility_bins(values: pd.Series) -> list[float] | None:
    clean = pd.to_numeric(values, errors='coerce').dropna()
    if clean.empty:
        return None
    quantiles = clean.quantile([1 / 3, 2 / 3]).to_numpy()
    if len(np.unique(quantiles)) < 2:
        return None
    return [-np.inf, float(quantiles[0]), float(quantiles[1]), np.inf]


def assign_volatility_group(values: pd.Series, bins: list[float] | None) -> pd.Series:
    labels = ['低', '中', '高']
    if bins is None:
        return pd.Series(['中'] * len(values), index=values.index)
    groups = pd.cut(values, bins=bins, labels=labels, include_lowest=True)
    return groups.astype(object).fillna('中')


def preprocess_data(df, scaler: StandardScaler | None = None, fit_scaler: bool = True):
    """
    预处理数据：计算210日波动率，构建32日滑动窗口样本
    
    关键修正：
    1. y_xgb 改为预测 target_5d_return（T+5到T+1的开盘价收益率）
    2. GRU 目标改为预测收益率而非绝对值
    3. 只保留有效的5日收益率样本（需要至少5天后的数据）
    4. 输入窗口以 T 日收盘后的可见信息为终点，目标为 T+1 到 T+5
    """
    df = clean_market_data(df)
    
    # 计算 T+1 和 T+5 的开盘价
    df['T+1_open'] = df.groupby('股票代码')['开盘'].shift(-1)
    df['T+5_open'] = df.groupby('股票代码')['开盘'].shift(-5)
    
    # 计算正确的5日收益率目标：(T+5开盘 - T+1开盘) / T+1开盘
    df['target_5d_return'] = (df['T+5_open'] - df['T+1_open']) / (df['T+1_open'] + 1e-8)
    
    X_list, y_gru_list, y_xgb_list = [], [], []
    info_list = []
    
    if scaler is None:
        if not fit_scaler:
            raise ValueError("fit_scaler=False 时必须传入已训练的 scaler")
        scaler = fit_feature_scaler(df)
    
    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        # 至少需要 SEQ_LEN + 5 天数据（32天历史 + 5天未来）
        if len(group) <= SEQ_LEN + 5:
            continue
            
        # 提取 210 日的历史单日涨跌幅绝对值平均值 (波动率)
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 提取特征并使用全局标准化
        features_data = group[FEATURES].values
        scaled_features = scaler.transform(features_data)
        
        # 用截至 T 日的 SEQ_LEN 天信息，预测 T+1 到 T+5 的收益。
        for target_idx in range(SEQ_LEN - 1, len(group) - 5):
            x_window = scaled_features[target_idx - SEQ_LEN + 1 : target_idx + 1]
            target_row = group.iloc[target_idx]

            # 检查 target_5d_return 是否有效
            if pd.isna(target_row['target_5d_return']):
                continue
            
            # GRU 预测未来收益率相关指标（改为预测收益率而非绝对值）
            y_gru = target_row[TARGET_GRU].values
            
            # XGBoost 最终目标：5日开盘收益率（关键修正！）
            y_xgb = target_row['target_5d_return']
            
            X_list.append(x_window)
            y_gru_list.append(y_gru)
            y_xgb_list.append(y_xgb)
            
            # 保存第33天的基准信息（供阶段二使用）
            info_list.append({
                '股票代码': stock_code,
                '日期': target_row['日期'],
                'volatility_210d': target_row['volatility_210d'],
                **dict(zip([f"orig_{f}" for f in FEATURES], features_data[target_idx]))
            })
            
    return (
        np.array(X_list),
        np.array(y_gru_list),
        np.array(y_xgb_list),
        pd.DataFrame(info_list),
        scaler,
    )


def preprocess_test_data(df, scaler: StandardScaler):
    """
    专门用于推理测试集的预处理：
    只提取每只股票最近的 32 天作为输入，不计算未来的 label (T+5)。
    """
    df = clean_market_data(df)
    
    X_list = []
    info_list = []

    for stock_code, group in df.groupby('股票代码'):
        group = group.reset_index(drop=True)
        if len(group) < SEQ_LEN:
            continue # 如果某只股票历史不足32天，只能舍弃
            
        group['abs_PCR'] = group['涨跌幅'].abs()
        group['volatility_210d'] = group['abs_PCR'].rolling(window=VOL_WINDOW, min_periods=1).mean()
        
        # 只取该股票最后 SEQ_LEN 天的数据
        latest_window = group.iloc[-SEQ_LEN:].copy()
        
        # 特征标准化
        features_data = latest_window[FEATURES].values
        scaled_features = scaler.transform(features_data)
        
        X_list.append(scaled_features)
        
        # 保存基准信息用于后续 XGBoost (取最后一天的日期、波动率和原始特征)
        last_row = latest_window.iloc[-1]
        info_list.append({
            '股票代码': stock_code,
            '日期': last_row['日期'],
            'volatility_210d': last_row['volatility_210d'],
            **dict(zip([f"orig_{f}" for f in FEATURES], features_data[-1]))
        })
            
    return np.array(X_list), pd.DataFrame(info_list)
