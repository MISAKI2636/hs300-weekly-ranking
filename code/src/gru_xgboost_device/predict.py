import os
import pickle
import warnings

import numpy as np
import pandas as pd
import torch

from config import *
from device_utils import select_compute_device, xgb_device_from_torch_device
from feature_engineering import add_technical_indicators
from model import StockGRU
from utils import (
    assign_volatility_group,
    filter_before_date,
    get_test_start_date,
    normalize_stock_code,
    preprocess_test_data,
)

warnings.filterwarnings('ignore')


def _required_file(path: str, hint: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 {hint}: {path}。请先重新运行 train.sh 生成新版模型产物。")
    return path


def _load_pickle(path: str, hint: str):
    with open(_required_file(path, hint), 'rb') as f:
        return pickle.load(f)


def _load_history_frame(data_path: str) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"找不到行情数据文件: {data_path}")

    raw_df = pd.read_csv(data_path)
    raw_df['日期'] = pd.to_datetime(raw_df['日期'], errors='coerce')
    test_start = get_test_start_date(DATA_DIR, TEST_FILE)

    if test_start is not None:
        before_rows = len(raw_df)
        raw_df = filter_before_date(raw_df, test_start)
        print(
            f">>> [Predict] 检测到测试集从 {test_start.date()} 开始，"
            f"预测只使用该日期之前历史: {before_rows} -> {len(raw_df)} 行"
        )

    if raw_df.empty:
        raise ValueError("预测历史数据为空，请检查 train.csv 与 test.csv 的日期范围")

    raw_df['股票代码'] = normalize_stock_code(raw_df['股票代码'])
    if USE_TECHNICAL_FEATURES:
        print(">>> [Predict] 计算技术指标...")
        raw_df = add_technical_indicators(raw_df)
    else:
        print(">>> [Predict] 跳过技术指标升维，仅使用原始 HS300 行情特征。")
    latest_date = pd.to_datetime(raw_df['日期']).max()
    print(f">>> [Predict] 最后可见交易日: {latest_date.date()}，预测下一交易周")
    return raw_df, test_start


def _predict_gru_features(model: StockGRU, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), GRU_BATCH_SIZE):
            batch_x = torch.FloatTensor(X[i : i + GRU_BATCH_SIZE]).to(device)
            batch_preds = model(batch_x).cpu().numpy()
            preds.append(batch_preds)
    return np.concatenate(preds, axis=0)


def _predict_xgb(
    info_df: pd.DataFrame,
    xgb_models: dict,
    volatility_bins: list[float] | None,
    xgb_device: str,
) -> pd.DataFrame:
    info_df = info_df.copy()
    info_df['vol_group'] = assign_volatility_group(info_df['volatility_210d'], volatility_bins)
    xgb_features = [f"orig_{feature}" for feature in FEATURES] + [GRU_PRED_FEATURE]
    fallback_model = next(iter(xgb_models.values()))

    info_df['xgb_pred_5d_return'] = 0.0
    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group]
        if len(group_df) == 0:
            continue
        model = xgb_models.get(group, fallback_model)
        if hasattr(model, 'set_params'):
            model.set_params(device=xgb_device)
        info_df.loc[group_df.index, 'xgb_pred_5d_return'] = model.predict(group_df[xgb_features].values)
    return info_df


def _portfolio_weights_for_scores(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return np.array([], dtype=float)

    if PORTFOLIO_WEIGHT_MODE == 'top1':
        weights = np.zeros(len(scores), dtype=float)
        weights[0] = 1.0
        return weights

    if PORTFOLIO_WEIGHT_MODE == 'equal_weight_topn':
        return np.ones(len(scores), dtype=float) / len(scores)

    positive_scores = np.clip(scores.astype(float) - PORTFOLIO_MIN_PRED_RETURN, 0.0, None)
    if positive_scores.sum() <= 0:
        weights = np.ones(len(scores), dtype=float) / len(scores)
    elif PORTFOLIO_WEIGHT_MODE == 'dynamic_softmax_positive':
        active_scores = positive_scores[positive_scores > 0]
        temperature = PORTFOLIO_SCORE_TEMPERATURE
        if temperature is None or float(temperature) <= 0:
            temperature = max(float(np.std(active_scores)), 1e-6)
        logits = positive_scores / float(temperature)
        logits = logits - logits.max()
        exp_scores = np.exp(np.clip(logits, -50, 50)) * (positive_scores > 0)
        weights = exp_scores / exp_scores.sum()
    else:
        weights = positive_scores / positive_scores.sum()

    if PORTFOLIO_WEIGHT_MODE in {'capped_proportional_positive', 'dynamic_softmax_positive'}:
        weights = _cap_and_redistribute_weights(weights, PORTFOLIO_MAX_WEIGHT)
    return weights


def _cap_and_redistribute_weights(weights: np.ndarray, max_weight: float) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    if len(weights) == 0:
        return weights
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
    total = weights.sum()
    if total <= 0:
        return np.ones(len(weights), dtype=float) / len(weights)

    weights = weights / total
    max_weight = float(max_weight)
    if max_weight <= 0:
        return np.ones(len(weights), dtype=float) / len(weights)

    capped = np.zeros(len(weights), dtype=bool)
    for _ in range(len(weights)):
        over_cap = (weights > max_weight) & (~capped)
        if not over_cap.any():
            break
        capped |= over_cap
        weights[over_cap] = max_weight
        remaining_weight = max(0.0, 1.0 - weights[capped].sum())
        uncapped = ~capped
        if not uncapped.any() or remaining_weight <= 0:
            weights[uncapped] = 0.0
            break
        base = weights[uncapped]
        if base.sum() <= 0:
            weights[uncapped] = remaining_weight / uncapped.sum()
        else:
            weights[uncapped] = base / base.sum() * remaining_weight
    return weights


def _portfolio_signal_snapshot(info_df: pd.DataFrame) -> dict[str, float]:
    if info_df.empty:
        return {
            'top_score': float('-inf'),
            'top5_avg_score': float('-inf'),
            'positive_breadth': 0.0,
        }

    ranked = info_df.sort_values(by='xgb_pred_5d_return', ascending=False)
    top_scores = ranked['xgb_pred_5d_return'].head(PORTFOLIO_MAX_STOCKS).to_numpy(dtype=float)
    return {
        'top_score': float(top_scores[0]) if len(top_scores) else float('-inf'),
        'top5_avg_score': float(top_scores.mean()) if len(top_scores) else float('-inf'),
        'positive_breadth': float(
            (info_df['xgb_pred_5d_return'] > PORTFOLIO_MIN_PRED_RETURN).mean()
        ),
    }


def _decide_exposure(
    signals: dict[str, float],
    exposure_calibration: dict[str, object] | None,
) -> tuple[float, str]:
    if not PORTFOLIO_USE_VALIDATION_EXPOSURE_FILTER:
        return 1.0, 'filter_disabled'
    if not exposure_calibration or not exposure_calibration.get('thresholds'):
        return 1.0, 'missing_calibration'
    if exposure_calibration.get('enabled') is False:
        return 1.0, 'calibration_disabled'

    thresholds = exposure_calibration.get('thresholds', {})
    exposures = exposure_calibration.get('exposures', {})
    signal_columns = exposure_calibration.get(
        'signal_columns',
        ['top_score', 'top5_avg_score', 'positive_breadth'],
    )
    signal_columns = [col for col in signal_columns if col in signals]
    if not signal_columns:
        signal_columns = ['top_score', 'top5_avg_score', 'positive_breadth']

    full_thresholds = thresholds.get('full', {})
    if full_thresholds and all(
        signals[col] >= float(full_thresholds.get(col, float('inf'))) for col in signal_columns
    ):
        return float(exposures.get('full', PORTFOLIO_FULL_EXPOSURE)), 'full'

    reduced_thresholds = thresholds.get('reduced', {})
    if reduced_thresholds and all(
        signals[col] >= float(reduced_thresholds.get(col, float('inf'))) for col in signal_columns
    ):
        return float(exposures.get('reduced', PORTFOLIO_REDUCED_EXPOSURE)), 'reduced'

    empty_exposure = float(exposures.get('empty', PORTFOLIO_EMPTY_EXPOSURE))
    if (
        empty_exposure <= 0
        and not PORTFOLIO_ALLOW_EMPTY_PORTFOLIO
        and signals.get('top_score', float('-inf')) > PORTFOLIO_MIN_PRED_RETURN
        and signals.get('top5_avg_score', float('-inf')) > PORTFOLIO_MIN_PRED_RETURN
    ):
        return float(PORTFOLIO_CASH_FALLBACK_EXPOSURE), 'fallback_reduced'

    return empty_exposure, 'cash'


def _format_signal(value: float, percent: bool = False) -> str:
    if not np.isfinite(value):
        return 'nan'
    if percent:
        return f"{value:.2%}"
    return f"{value:.6f}"


def _floor_weights(weights: np.ndarray) -> np.ndarray:
    decimals = int(PORTFOLIO_WEIGHT_DECIMALS)
    scale = 10 ** decimals
    weights = np.floor(weights * scale) / scale
    if weights.sum() > 1.0:
        weights = weights / weights.sum()
        weights = np.floor(weights * scale) / scale
    return np.round(weights, decimals)


def _build_weighted_portfolio(
    info_df: pd.DataFrame,
    exposure_calibration: dict[str, object] | None,
) -> pd.DataFrame:
    signals = _portfolio_signal_snapshot(info_df)
    exposure, exposure_tier = _decide_exposure(signals, exposure_calibration)
    print(
        ">>> [Predict] 仓位信号: "
        f"top={_format_signal(signals['top_score'])}, "
        f"top5_avg={_format_signal(signals['top5_avg_score'])}, "
        f"breadth={_format_signal(signals['positive_breadth'], percent=True)}, "
        f"tier={exposure_tier}, exposure={exposure:.2%}"
    )
    if exposure <= 0:
        print(">>> [Predict] 仓位过滤判定为弱信号，输出空仓组合以保留现金")
        return pd.DataFrame(columns=['stock_id', 'weight'])

    ranked = info_df.sort_values(by='xgb_pred_5d_return', ascending=False)
    candidates = ranked[ranked['xgb_pred_5d_return'] > PORTFOLIO_MIN_PRED_RETURN].head(
        PORTFOLIO_MAX_STOCKS
    ).copy()

    if candidates.empty:
        print(">>> [Predict] 所有预测收益均非正，输出空仓组合以保留现金")
        return pd.DataFrame(columns=['stock_id', 'weight'])

    weights = _portfolio_weights_for_scores(candidates['xgb_pred_5d_return'].to_numpy(dtype=float))
    weights = weights * exposure
    weights = _floor_weights(weights)
    if weights.sum() == 0:
        weights[0] = min(exposure, PORTFOLIO_MAX_WEIGHT)

    result_df = pd.DataFrame(
        {
            'stock_id': normalize_stock_code(candidates['股票代码']),
            'weight': weights,
        }
    )
    print(
        f">>> [Predict] 组合策略: {PORTFOLIO_WEIGHT_MODE}, "
        f"持仓数: {(result_df['weight'] > 0).sum()}, 权重和: {result_df['weight'].sum():.4f}"
    )
    return result_df[result_df['weight'] > 0].reset_index(drop=True)


def main() -> None:
    data_path = os.path.join(DATA_DIR, TRAIN_FILE)
    gru_model_path = os.path.join(MODEL_DIR, GRU_MODEL_FILE)
    xgb_model_path = os.path.join(MODEL_DIR, XGB_MODEL_FILE)
    scaler_path = os.path.join(MODEL_DIR, SCALER_FILE)
    metadata_path = os.path.join(MODEL_DIR, METADATA_FILE)
    output_path = os.path.join(OUTPUT_DIR, 'result.csv')

    metadata = _load_pickle(metadata_path, '训练元数据')
    if metadata.get('features') != FEATURES:
        raise ValueError("当前代码特征列表与模型元数据不一致，请重新运行 train.sh")

    scaler = _load_pickle(scaler_path, '特征标准化器')
    xgb_models = _load_pickle(xgb_model_path, 'XGBoost 模型')
    volatility_bins = metadata.get('volatility_bins')

    raw_df, _ = _load_history_frame(data_path)

    required_len = max(VOL_WINDOW, SEQ_LEN)
    print(f">>> [Predict] 每只股票最多保留最近 {required_len} 天历史用于推理...")
    df_history = raw_df.groupby('股票代码').tail(required_len).reset_index(drop=True)

    print(">>> [Predict] 构建最新时序样本...")
    X_test, info_df = preprocess_test_data(df_history, scaler)
    if len(X_test) == 0:
        raise ValueError("X_test 为空，请检查每只股票是否至少有 SEQ_LEN 天历史")
    X_test = X_test.astype('float32')
    print(f">>> [Predict] X_test shape: {X_test.shape}")

    print("\n>>> [Predict] 加载 GRU 并提取预测特征...")
    device = select_compute_device(require_cuda=PREDICT_REQUIRE_CUDA, caller="Predict")
    gru_model = StockGRU(
        input_dim=GRU_INPUT_DIM,
        hidden_dim=GRU_HIDDEN_DIM,
        num_layers=GRU_NUM_LAYERS,
        output_dim=GRU_OUTPUT_DIM,
        dropout=GRU_DROPOUT,
    ).to(device)
    gru_model.load_state_dict(torch.load(_required_file(gru_model_path, 'GRU 模型'), map_location=device))
    gru_features = _predict_gru_features(gru_model, X_test, device).reshape(len(X_test), -1)
    info_df[GRU_PRED_FEATURE] = gru_features[:, 0]

    print("\n>>> [Predict] 使用 XGBoost 预测 5 日收益...")
    info_df = _predict_xgb(info_df, xgb_models, volatility_bins, xgb_device_from_torch_device(device))

    print("\n>>> [Predict] 生成动态权重组合...")
    result_df = _build_weighted_portfolio(info_df, metadata.get('xgb_exposure_calibration'))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_df.to_csv(
        output_path,
        index=False,
        encoding='utf-8',
        float_format=f"%.{int(PORTFOLIO_WEIGHT_DECIMALS)}f",
    )

    print("\n>>> [Done] 预测完成")
    print(result_df)
    print(f">>> 结果已写入: {output_path}")


if __name__ == '__main__':
    import multiprocessing as mp

    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
