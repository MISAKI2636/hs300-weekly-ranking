import os
import pickle
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from torch.utils.data import DataLoader, Subset

from config import *
from device_utils import select_compute_device, xgb_device_from_torch_device
from feature_engineering import add_technical_indicators
from model import StockGRU
from utils import (
    TimeSeriesDataset,
    assign_volatility_group,
    filter_before_date,
    fit_feature_scaler,
    get_test_start_date,
    make_volatility_bins,
    preprocess_data,
)

warnings.filterwarnings('ignore')

EXTERNAL_FEATURE_MARKERS = ("\u5317\u5411", "\u6e2f\u80a1")
EXTERNAL_FEATURE_MARKERS_LOWER = (
    "hk_",
    "ah_price_ratio",
    "northbound",
    "southbound",
)


def _is_external_market_column(column: str) -> bool:
    name = str(column)
    lower_name = name.lower()
    return any(marker in name for marker in EXTERNAL_FEATURE_MARKERS) or any(
        marker in lower_name for marker in EXTERNAL_FEATURE_MARKERS_LOWER
    )


def _validate_feature_set() -> None:
    blocked_features = [feature for feature in FEATURES if _is_external_market_column(feature)]
    if blocked_features:
        raise ValueError(
            "FEATURES contains northbound/HK market features, which are disabled for A-share prediction: "
            f"{blocked_features}"
        )


def _drop_external_market_features(df: pd.DataFrame) -> pd.DataFrame:
    external_cols = [col for col in df.columns if _is_external_market_column(col)]
    if not external_cols:
        return df

    print(f">>> [Train] Dropping disabled northbound/HK features: {external_cols}")
    return df.drop(columns=external_cols)


def _clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _build_time_split(info_df: pd.DataFrame, val_ratio: float) -> tuple[list[int], list[int], pd.Timestamp]:
    unique_dates = np.array(sorted(pd.to_datetime(info_df['日期']).dt.normalize().unique()))
    if len(unique_dates) < 10:
        raise ValueError("可用于训练的日期太少，无法做时间序列验证切分")

    split_pos = max(1, int(len(unique_dates) * (1 - val_ratio)))
    split_pos = min(split_pos, len(unique_dates) - 1)
    val_start = pd.Timestamp(unique_dates[split_pos])
    embargo_days = max(0, int(VALIDATION_EMBARGO_DAYS))
    train_cutoff_pos = max(1, split_pos - embargo_days)
    train_end = pd.Timestamp(unique_dates[train_cutoff_pos])

    sample_dates = pd.to_datetime(info_df['日期']).dt.normalize()
    train_idx = info_df.index[sample_dates < train_end].tolist()
    val_idx = info_df.index[sample_dates >= val_start].tolist()
    if not train_idx or not val_idx:
        raise ValueError("时间序列切分后训练集或验证集为空")

    return train_idx, val_idx, val_start


def _infer_validation_start(df: pd.DataFrame, val_ratio: float) -> pd.Timestamp:
    unique_dates = np.array(sorted(pd.to_datetime(df['日期']).dt.normalize().unique()))
    split_pos = max(1, int(len(unique_dates) * (1 - val_ratio)))
    split_pos = min(split_pos, len(unique_dates) - 1)
    return pd.Timestamp(unique_dates[split_pos])


def _make_loader(dataset: TimeSeriesDataset, indices: list[int], shuffle: bool) -> DataLoader:
    num_workers = 0 if os.name == 'nt' else 4
    kwargs = {
        'batch_size': GRU_BATCH_SIZE,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': torch.cuda.is_available(),
    }
    if num_workers > 0:
        kwargs['prefetch_factor'] = 2
    return DataLoader(Subset(dataset, indices), **kwargs)


def _predict_gru_features(model: StockGRU, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), GRU_BATCH_SIZE):
            batch_x = torch.FloatTensor(X[i : i + GRU_BATCH_SIZE]).to(device)
            batch_preds = model(batch_x).cpu().numpy()
            preds.append(batch_preds)
    return np.concatenate(preds, axis=0)


def _clip_targets_by_train_quantiles(
    y_values: np.ndarray,
    train_idx: list[int],
) -> tuple[np.ndarray, tuple[float, float]]:
    train_targets = y_values[train_idx]
    lower_q, upper_q = TARGET_CLIP_QUANTILES
    lower, upper = np.quantile(train_targets, [lower_q, upper_q])
    clipped = np.clip(y_values, lower, upper)
    clipped_count = int(np.count_nonzero(clipped != y_values))
    print(
        f">>> [Train] 目标收益裁剪: [{lower:.6f}, {upper:.6f}]，"
        f"裁剪样本 {clipped_count}/{len(y_values)}"
    )
    return clipped, (float(lower), float(upper))


def _make_xgb_sample_weights(y_values: np.ndarray) -> np.ndarray:
    positive_targets = np.clip(np.asarray(y_values, dtype=float), 0.0, None)
    positive_nonzero = positive_targets[positive_targets > 0]
    if len(positive_nonzero) == 0:
        return np.ones(len(y_values), dtype=float)

    scale = float(np.quantile(positive_nonzero, XGB_POSITIVE_WEIGHT_QUANTILE))
    if not np.isfinite(scale) or scale <= 1e-8:
        scale = float(np.mean(positive_nonzero))
    if not np.isfinite(scale) or scale <= 1e-8:
        return np.ones(len(y_values), dtype=float)

    boosted = np.clip(positive_targets / scale, 0.0, 1.0)
    return 1.0 + XGB_POSITIVE_WEIGHT_STRENGTH * boosted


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


def _portfolio_signal_snapshot(day_df: pd.DataFrame) -> dict[str, float]:
    if day_df.empty:
        return {
            'top_score': float('-inf'),
            'top5_avg_score': float('-inf'),
            'positive_breadth': 0.0,
        }

    ranked = day_df.sort_values('xgb_pred_5d_return', ascending=False)
    top_scores = ranked['xgb_pred_5d_return'].head(PORTFOLIO_MAX_STOCKS).to_numpy(dtype=float)
    return {
        'top_score': float(top_scores[0]) if len(top_scores) else float('-inf'),
        'top5_avg_score': float(top_scores.mean()) if len(top_scores) else float('-inf'),
        'positive_breadth': float(
            (day_df['xgb_pred_5d_return'] > PORTFOLIO_MIN_PRED_RETURN).mean()
        ),
    }


def _build_validation_signal_frame(val_pred_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, day_df in val_pred_df.groupby('日期'):
        row = {'日期': pd.Timestamp(date).normalize()}
        row.update(_portfolio_signal_snapshot(day_df))
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_quantile(values: pd.Series, quantile: float) -> float:
    clean = pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return 0.0
    return float(clean.quantile(float(np.clip(quantile, 0.0, 1.0))))


def _configured_exposure_signal_columns() -> list[str]:
    available = {'top_score', 'top5_avg_score', 'positive_breadth'}
    columns = [
        col for col in PORTFOLIO_EXPOSURE_SIGNAL_COLUMNS
        if col in available
    ]
    return columns or ['top5_avg_score', 'top_score']


def _weekly_anchor_dates(dates: np.ndarray | pd.Series) -> list[pd.Timestamp]:
    date_series = (
        pd.Series(pd.to_datetime(dates, errors='coerce'))
        .dropna()
        .dt.normalize()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    if date_series.empty:
        return []

    if WEEKLY_BACKTEST_ANCHOR_MODE == 'calendar_week_first':
        week_frame = pd.DataFrame({'date': date_series})
        week_frame['week'] = week_frame['date'].dt.to_period('W-SUN')
        return [pd.Timestamp(value) for value in week_frame.groupby('week')['date'].first()]

    step_days = max(1, int(WEEKLY_BACKTEST_STEP_DAYS))
    return [pd.Timestamp(value) for value in date_series.iloc[::step_days]]


def _threshold_mask(
    decision_df: pd.DataFrame,
    thresholds: dict[str, float],
    signal_columns: list[str],
) -> np.ndarray:
    mask = np.ones(len(decision_df), dtype=bool)
    for col in signal_columns:
        mask &= decision_df[col].to_numpy(dtype=float) >= float(thresholds.get(col, float('inf')))
    return mask


def _thresholds_from_quantiles(
    decision_df: pd.DataFrame,
    signal_columns: list[str],
    full_quantile: float,
    reduced_quantile: float,
) -> dict[str, dict[str, float]]:
    return {
        'full': {
            col: _safe_quantile(decision_df[col], full_quantile) for col in signal_columns
        },
        'reduced': {
            col: _safe_quantile(decision_df[col], reduced_quantile) for col in signal_columns
        },
    }


def _build_weekly_decision_frame(val_pred_df: pd.DataFrame) -> pd.DataFrame:
    val_pred_df = val_pred_df.copy()
    val_pred_df['日期'] = pd.to_datetime(val_pred_df['日期']).dt.normalize()

    rows = []
    for anchor_date in _weekly_anchor_dates(val_pred_df['日期'].unique()):
        day_df = val_pred_df[val_pred_df['日期'] == anchor_date]
        if day_df.empty:
            continue

        score, positions, weight_sum = _score_prediction_day(day_df)
        row = {
            '日期': pd.Timestamp(anchor_date).normalize(),
            'base_score': float(score),
            'base_positions': int(positions),
            'base_weight_sum': float(weight_sum),
        }
        row.update(_portfolio_signal_snapshot(day_df))
        rows.append(row)
    return pd.DataFrame(rows)


def _score_exposure_policy(
    decision_df: pd.DataFrame,
    thresholds: dict[str, dict[str, float]],
    signal_columns: list[str],
) -> dict[str, object]:
    full_mask = _threshold_mask(decision_df, thresholds.get('full', {}), signal_columns)
    reduced_mask = _threshold_mask(decision_df, thresholds.get('reduced', {}), signal_columns)

    exposures = np.full(len(decision_df), float(PORTFOLIO_EMPTY_EXPOSURE), dtype=float)
    exposures[reduced_mask] = float(PORTFOLIO_REDUCED_EXPOSURE)
    exposures[full_mask] = float(PORTFOLIO_FULL_EXPOSURE)
    if not PORTFOLIO_ALLOW_EMPTY_PORTFOLIO:
        fallback_mask = (
            (exposures <= 0)
            & (decision_df['top_score'].to_numpy(dtype=float) > PORTFOLIO_MIN_PRED_RETURN)
            & (decision_df['top5_avg_score'].to_numpy(dtype=float) > PORTFOLIO_MIN_PRED_RETURN)
        )
        exposures[fallback_mask] = float(PORTFOLIO_CASH_FALLBACK_EXPOSURE)

    scores = decision_df['base_score'].to_numpy(dtype=float) * exposures
    positions = np.where(exposures > 0, decision_df['base_positions'].to_numpy(dtype=int), 0)
    weight_sums = decision_df['base_weight_sum'].to_numpy(dtype=float) * exposures

    metrics = _summarize_validation_scores(
        scores.tolist(),
        positions.tolist(),
        weight_sums.tolist(),
        'weeks',
    )
    metrics['active_rate'] = float((exposures > 0).mean())
    metrics['full_rate'] = float((exposures >= PORTFOLIO_FULL_EXPOSURE).mean())
    metrics['avg_exposure'] = float(exposures.mean())
    objective = (
        metrics['mean_score']
        - float(PORTFOLIO_CALIBRATION_STD_PENALTY) * metrics['std_score']
        + float(PORTFOLIO_CALIBRATION_DOWNSIDE_WEIGHT) * metrics['min_score']
        + float(PORTFOLIO_CALIBRATION_WIN_RATE_WEIGHT) * (metrics['win_rate'] - 0.5)
    )
    return {
        'metrics': metrics,
        'objective': float(objective),
    }


def _calculate_exposure_calibration(val_pred_df: pd.DataFrame) -> dict[str, object]:
    signal_df = _build_validation_signal_frame(val_pred_df)
    if signal_df.empty:
        return {}

    full_quantile = float(np.clip(PORTFOLIO_FULL_SIGNAL_QUANTILE, 0.0, 1.0))
    reduced_quantile = float(np.clip(PORTFOLIO_REDUCED_SIGNAL_QUANTILE, 0.0, full_quantile))
    signal_columns = _configured_exposure_signal_columns()
    signal_summary = {
        col: {
            'mean': float(signal_df[col].mean()),
            'median': float(signal_df[col].median()),
            'min': float(signal_df[col].min()),
            'max': float(signal_df[col].max()),
        }
        for col in ['top_score', 'top5_avg_score', 'positive_breadth']
    }

    decision_df = _build_weekly_decision_frame(val_pred_df)
    if decision_df.empty:
        thresholds = _thresholds_from_quantiles(
            signal_df,
            signal_columns,
            full_quantile,
            reduced_quantile,
        )
        calibration_metrics = {}
        calibration_objective = None
        selected_full_quantile = full_quantile
        selected_reduced_quantile = reduced_quantile
        selected_valid = False
        candidate_count = 0
    else:
        full_grid = sorted(set(PORTFOLIO_EXPOSURE_FULL_QUANTILE_GRID + [full_quantile]))
        reduced_grid = sorted(set(PORTFOLIO_EXPOSURE_REDUCED_QUANTILE_GRID + [reduced_quantile]))
        best_candidate = None
        best_valid_candidate = None
        candidate_count = 0

        for candidate_full_quantile in full_grid:
            candidate_full_quantile = float(np.clip(candidate_full_quantile, 0.0, 1.0))
            for candidate_reduced_quantile in reduced_grid:
                candidate_reduced_quantile = float(
                    np.clip(candidate_reduced_quantile, 0.0, candidate_full_quantile)
                )
                thresholds_candidate = _thresholds_from_quantiles(
                    decision_df,
                    signal_columns,
                    candidate_full_quantile,
                    candidate_reduced_quantile,
                )
                scored = _score_exposure_policy(
                    decision_df,
                    thresholds_candidate,
                    signal_columns,
                )
                metrics = scored['metrics']
                candidate = {
                    'full_quantile': candidate_full_quantile,
                    'reduced_quantile': candidate_reduced_quantile,
                    'thresholds': thresholds_candidate,
                    'metrics': metrics,
                    'objective': scored['objective'],
                }
                candidate_count += 1

                if best_candidate is None or candidate['objective'] > best_candidate['objective']:
                    best_candidate = candidate

                is_valid = (
                    metrics['avg_exposure'] >= PORTFOLIO_CALIBRATION_MIN_AVG_EXPOSURE
                    and metrics['active_rate'] >= PORTFOLIO_CALIBRATION_MIN_ACTIVE_RATE
                )
                if is_valid and (
                    best_valid_candidate is None
                    or candidate['objective'] > best_valid_candidate['objective']
                ):
                    best_valid_candidate = candidate

        selected = best_valid_candidate or best_candidate
        thresholds = selected['thresholds']
        calibration_metrics = selected['metrics']
        calibration_objective = selected['objective']
        selected_full_quantile = selected['full_quantile']
        selected_reduced_quantile = selected['reduced_quantile']
        selected_valid = best_valid_candidate is not None

    return {
        'enabled': bool(PORTFOLIO_USE_VALIDATION_EXPOSURE_FILTER),
        'calibration_mode': 'weekly_score_grid',
        'signal_columns': signal_columns,
        'full_quantile': selected_full_quantile,
        'reduced_quantile': selected_reduced_quantile,
        'thresholds': thresholds,
        'exposures': {
            'full': float(PORTFOLIO_FULL_EXPOSURE),
            'reduced': float(PORTFOLIO_REDUCED_EXPOSURE),
            'empty': float(PORTFOLIO_EMPTY_EXPOSURE),
        },
        'signal_summary': signal_summary,
        'validation_days': int(len(signal_df)),
        'validation_weeks': int(len(decision_df)),
        'calibration_metrics': calibration_metrics,
        'calibration_objective': calibration_objective,
        'calibration_candidates': int(candidate_count),
        'calibration_selected_valid': bool(selected_valid),
    }


def _decide_exposure(
    signals: dict[str, float],
    exposure_calibration: dict[str, object] | None,
) -> tuple[float, str]:
    if not PORTFOLIO_USE_VALIDATION_EXPOSURE_FILTER or not exposure_calibration:
        return 1.0, 'unfiltered'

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


def _score_prediction_day(
    day_df: pd.DataFrame,
    exposure_calibration: dict[str, object] | None = None,
) -> tuple[float, int, float]:
    signals = _portfolio_signal_snapshot(day_df)
    exposure, _ = _decide_exposure(signals, exposure_calibration)
    if exposure <= 0:
        return 0.0, 0, 0.0

    ranked = day_df.sort_values('xgb_pred_5d_return', ascending=False)
    candidates = ranked[ranked['xgb_pred_5d_return'] > PORTFOLIO_MIN_PRED_RETURN].head(
        PORTFOLIO_MAX_STOCKS
    )
    if candidates.empty:
        return 0.0, 0, 0.0

    weights = _portfolio_weights_for_scores(candidates['xgb_pred_5d_return'].to_numpy())
    weights = weights * exposure
    score = float((candidates['target_5d_return_raw'].to_numpy() * weights).sum())
    return score, int(len(candidates)), float(weights.sum())


def _summarize_validation_scores(
    scores: list[float],
    position_counts: list[int],
    weight_sums: list[float],
    count_key: str,
) -> dict[str, float]:
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return {}

    position_counts_array = np.asarray(position_counts, dtype=float)
    weight_sums_array = np.asarray(weight_sums, dtype=float)
    return {
        count_key: int(len(scores)),
        'mean_score': float(scores.mean()),
        'median_score': float(np.median(scores)),
        'win_rate': float((scores > 0).mean()),
        'min_score': float(scores.min()),
        'max_score': float(scores.max()),
        'std_score': float(scores.std(ddof=0)),
        'risk_adjusted_score': float(scores.mean() - 0.5 * scores.std(ddof=0)),
        'avg_positions': float(position_counts_array.mean()),
        'avg_weight_sum': float(weight_sums_array.mean()),
    }


def _calculate_xgb_validation_metrics(
    val_pred_df: pd.DataFrame,
    exposure_calibration: dict[str, object] | None = None,
) -> dict[str, float]:
    if val_pred_df.empty:
        return {}

    daily_scores = []
    position_counts = []
    weight_sums = []
    for _, day_df in val_pred_df.groupby('日期'):
        score, positions, weight_sum = _score_prediction_day(day_df, exposure_calibration)
        daily_scores.append(score)
        position_counts.append(positions)
        weight_sums.append(weight_sum)

    return _summarize_validation_scores(daily_scores, position_counts, weight_sums, 'days')


def _calculate_weekly_backtest_metrics(
    val_pred_df: pd.DataFrame,
    exposure_calibration: dict[str, object] | None = None,
) -> dict[str, object]:
    if val_pred_df.empty:
        return {}

    val_pred_df = val_pred_df.copy()
    val_pred_df['日期'] = pd.to_datetime(val_pred_df['日期']).dt.normalize()
    anchor_dates = _weekly_anchor_dates(val_pred_df['日期'].unique())
    if len(anchor_dates) == 0:
        return {}

    weekly_scores = []
    position_counts = []
    weight_sums = []
    for anchor_date in anchor_dates:
        day_df = val_pred_df[val_pred_df['日期'] == anchor_date]
        if day_df.empty:
            continue
        score, positions, weight_sum = _score_prediction_day(day_df, exposure_calibration)
        weekly_scores.append(score)
        position_counts.append(positions)
        weight_sums.append(weight_sum)

    metrics = _summarize_validation_scores(weekly_scores, position_counts, weight_sums, 'weeks')
    if metrics:
        metrics['anchor_mode'] = WEEKLY_BACKTEST_ANCHOR_MODE
        metrics['step_trading_days'] = int(max(1, int(WEEKLY_BACKTEST_STEP_DAYS)))
        metrics['first_anchor_date'] = str(pd.Timestamp(anchor_dates[0]).date())
        metrics['last_anchor_date'] = str(pd.Timestamp(anchor_dates[-1]).date())
    return metrics


def _fit_group_xgb_model(
    group_name: str,
    group_df: pd.DataFrame,
    train_idx: list[int],
    val_idx: list[int],
    xgb_features: list[str],
    xgb_params: dict,
) -> tuple[xgb.XGBRegressor, dict, pd.DataFrame]:
    train_mask = group_df.index.isin(train_idx)
    val_mask = group_df.index.isin(val_idx)
    train_df = group_df[train_mask]
    val_df = group_df[val_mask]
    if train_df.empty:
        raise ValueError(f"{group_name}波动率组训练样本为空")

    eval_model_params = dict(xgb_params)
    best_n_estimators = int(eval_model_params.get('n_estimators', 100))
    val_pred_df = pd.DataFrame()
    summary = {
        'train_samples': int(len(train_df)),
        'val_samples': int(len(val_df)),
        'best_iteration': None,
        'val_rmse': None,
    }

    if not val_df.empty and XGB_EARLY_STOPPING_ROUNDS > 0:
        eval_model_params['early_stopping_rounds'] = XGB_EARLY_STOPPING_ROUNDS
        eval_model = xgb.XGBRegressor(**eval_model_params)
        eval_model.fit(
            train_df[xgb_features].values,
            train_df['target_5d_return'].values,
            sample_weight=_make_xgb_sample_weights(train_df['target_5d_return'].values),
            eval_set=[(val_df[xgb_features].values, val_df['target_5d_return'].values)],
            verbose=False,
        )

        val_pred = eval_model.predict(val_df[xgb_features].values)
        val_rmse = float(
            np.sqrt(np.mean((val_pred - val_df['target_5d_return_raw'].values) ** 2))
        )
        best_iteration = getattr(eval_model, 'best_iteration', None)
        if best_iteration is not None:
            best_n_estimators = max(1, int(best_iteration) + 1)
        summary.update(
            {
                'best_iteration': None if best_iteration is None else int(best_iteration),
                'val_rmse': val_rmse,
            }
        )

        val_pred_df = val_df[['股票代码', '日期', 'target_5d_return_raw']].copy()
        val_pred_df['xgb_pred_5d_return'] = val_pred

    final_params = dict(xgb_params)
    final_params['n_estimators'] = best_n_estimators
    final_model = xgb.XGBRegressor(**final_params)
    final_model.fit(
        group_df[xgb_features].values,
        group_df['target_5d_return'].values,
        sample_weight=_make_xgb_sample_weights(group_df['target_5d_return'].values),
    )
    return final_model, summary, val_pred_df


def _load_training_frame(csv_path: str) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到训练数据文件: {csv_path}")

    print(">>> [Train] 读取训练数据...")
    df = pd.read_csv(csv_path)
    df = _drop_external_market_features(df)
    df['日期'] = pd.to_datetime(df['日期'], errors='coerce')

    test_start = get_test_start_date(DATA_DIR, TEST_FILE)
    if test_start is not None:
        before_rows = len(df)
        df = filter_before_date(df, test_start)
        print(
            f">>> [Train] 检测到测试集从 {test_start.date()} 开始，"
            f"训练数据已过滤到该日期之前: {before_rows} -> {len(df)} 行"
        )

    if df.empty:
        raise ValueError("训练数据为空，请检查 train.csv 与 test.csv 的日期范围")

    if USE_TECHNICAL_FEATURES:
        print(">>> [Train] 计算技术指标...")
        df = add_technical_indicators(df)
    else:
        print(">>> [Train] 跳过技术指标升维，仅使用原始 HS300 行情特征。")
    return df, test_start


def train_pipeline(csv_path: str) -> None:
    _validate_feature_set()
    df, test_start = _load_training_frame(csv_path)

    print(">>> [Train] 构建无未来信息的时序样本...")
    scaler_val_start = _infer_validation_start(df, VAL_RATIO)
    scaler_train_df = df[pd.to_datetime(df['日期']).dt.normalize() < scaler_val_start]
    scaler = fit_feature_scaler(scaler_train_df)
    X, y_gru, y_xgb, info_df, scaler = preprocess_data(df, scaler=scaler, fit_scaler=False)
    if len(X) == 0:
        raise ValueError("没有生成任何训练样本，请检查数据长度和日期切分")

    X = X.astype('float32')
    y_gru = y_gru.astype('float32')
    y_xgb = y_xgb.astype('float32')

    train_idx, val_idx, val_start = _build_time_split(info_df, VAL_RATIO)
    print(
        f">>> [Train] 时间验证切分: 训练样本 {len(train_idx)}，"
        f"验证样本 {len(val_idx)}，验证起始日 {val_start.date()}"
    )

    y_xgb_raw = y_xgb.copy()
    y_xgb, target_clip_bounds = _clip_targets_by_train_quantiles(y_xgb, train_idx)
    if TARGET_GRU == ['target_5d_return']:
        y_gru = y_gru.copy()
        y_gru[:, 0] = y_xgb

    dataset = TimeSeriesDataset(X, y_gru)

    print("\n>>> [Train] 开始训练 GRU...")
    device = select_compute_device(require_cuda=TRAIN_REQUIRE_CUDA, caller="Train")

    gru_model = StockGRU(
        input_dim=GRU_INPUT_DIM,
        hidden_dim=GRU_HIDDEN_DIM,
        num_layers=GRU_NUM_LAYERS,
        output_dim=GRU_OUTPUT_DIM,
        dropout=GRU_DROPOUT,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(gru_model.parameters(), lr=GRU_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    train_loader = _make_loader(dataset, train_idx, shuffle=True)
    val_loader = _make_loader(dataset, val_idx, shuffle=False)

    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    best_model_state = None

    for epoch in range(GRU_EPOCHS):
        gru_model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = gru_model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru_model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / max(len(train_loader), 1)

        gru_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                preds = gru_model(batch_x)
                val_loss += criterion(preds, batch_y).item()

        avg_val_loss = val_loss / max(len(val_loader), 1)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = _clone_state_dict(gru_model)
            print(
                f"GRU Epoch [{epoch + 1}/{GRU_EPOCHS}], "
                f"Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f} (Best)"
            )
        else:
            patience_counter += 1
            print(
                f"GRU Epoch [{epoch + 1}/{GRU_EPOCHS}], "
                f"Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f} "
                f"(Patience: {patience_counter}/{patience})"
            )
            if patience_counter >= patience:
                print(f">>> [Train] Early stopping at epoch {epoch + 1}")
                break

    if best_model_state is not None:
        gru_model.load_state_dict(best_model_state)
        print(f">>> [Train] 已恢复最佳 GRU，验证损失: {best_val_loss:.6f}")

    print("\n>>> [Train] 提取 GRU 预测特征...")
    gru_features = _predict_gru_features(gru_model, X, device).reshape(len(X), -1)
    info_df[GRU_PRED_FEATURE] = gru_features[:, 0]
    info_df['target_5d_return'] = y_xgb
    info_df['target_5d_return_raw'] = y_xgb_raw

    print("\n>>> [Train] 开始训练 XGBoost 分组回归...")
    volatility_bins = make_volatility_bins(info_df['volatility_210d'])
    info_df['vol_group'] = assign_volatility_group(info_df['volatility_210d'], volatility_bins)

    xgb_models = {}
    xgb_summaries = {}
    xgb_val_predictions = []
    xgb_features = [f"orig_{feature}" for feature in FEATURES] + [GRU_PRED_FEATURE]
    xgb_params = dict(XGB_PARAMS)
    xgb_params['device'] = xgb_device_from_torch_device(device)

    for group in ['低', '中', '高']:
        group_df = info_df[info_df['vol_group'] == group]
        if len(group_df) == 0:
            continue

        model, summary, val_pred_df = _fit_group_xgb_model(
            group,
            group_df,
            train_idx,
            val_idx,
            xgb_features,
            xgb_params,
        )
        xgb_models[group] = model
        xgb_summaries[group] = summary
        if not val_pred_df.empty:
            xgb_val_predictions.append(val_pred_df)
        print(
            f"[{group}波动率组] XGBoost 训练完成，"
            f"训练/验证/全量样本: {summary['train_samples']}/"
            f"{summary['val_samples']}/{len(group_df)}，"
            f"最佳树数: {model.n_estimators}"
        )

    if not xgb_models:
        raise ValueError("XGBoost 未训练出任何分组模型")

    xgb_validation_metrics = {}
    xgb_weekly_backtest_metrics = {}
    xgb_exposure_calibration = {}
    xgb_gated_validation_metrics = {}
    xgb_gated_weekly_backtest_metrics = {}
    if xgb_val_predictions:
        xgb_val_df = pd.concat(xgb_val_predictions, ignore_index=True)
        xgb_validation_metrics = _calculate_xgb_validation_metrics(xgb_val_df)
        xgb_weekly_backtest_metrics = _calculate_weekly_backtest_metrics(xgb_val_df)
        xgb_exposure_calibration = _calculate_exposure_calibration(xgb_val_df)
        if xgb_exposure_calibration:
            xgb_gated_validation_metrics = _calculate_xgb_validation_metrics(
                xgb_val_df, xgb_exposure_calibration
            )
            xgb_gated_weekly_backtest_metrics = _calculate_weekly_backtest_metrics(
                xgb_val_df, xgb_exposure_calibration
            )
        print(
            ">>> [Train] XGBoost 时间验证组合分数: "
            f"mean={xgb_validation_metrics['mean_score']:.6f}, "
            f"median={xgb_validation_metrics['median_score']:.6f}, "
            f"win_rate={xgb_validation_metrics['win_rate']:.2%}, "
            f"days={xgb_validation_metrics['days']}, "
            f"risk_adj={xgb_validation_metrics['risk_adjusted_score']:.6f}"
        )
        if xgb_weekly_backtest_metrics:
            print(
                ">>> [Train] XGBoost 非重叠5日锚点回测: "
                f"mean={xgb_weekly_backtest_metrics['mean_score']:.6f}, "
                f"median={xgb_weekly_backtest_metrics['median_score']:.6f}, "
                f"win_rate={xgb_weekly_backtest_metrics['win_rate']:.2%}, "
                f"weeks={xgb_weekly_backtest_metrics['weeks']}, "
                f"risk_adj={xgb_weekly_backtest_metrics['risk_adjusted_score']:.6f}, "
                f"range={xgb_weekly_backtest_metrics['first_anchor_date']}~"
                f"{xgb_weekly_backtest_metrics['last_anchor_date']}"
            )
        if xgb_exposure_calibration:
            full_thresholds = xgb_exposure_calibration['thresholds']['full']
            reduced_thresholds = xgb_exposure_calibration['thresholds']['reduced']
            signal_columns = xgb_exposure_calibration.get('signal_columns', list(full_thresholds))
            full_text = ", ".join(
                f"{col}={full_thresholds[col]:.6f}" for col in signal_columns
            )
            reduced_text = ", ".join(
                f"{col}={reduced_thresholds[col]:.6f}" for col in signal_columns
            )
            calibration_metrics = xgb_exposure_calibration.get('calibration_metrics') or {}
            print(
                ">>> [Train] 仓位校准阈值: "
                f"full({full_text}); reduced({reduced_text}); "
                f"objective={xgb_exposure_calibration.get('calibration_objective')}"
            )
            if calibration_metrics:
                print(
                    ">>> [Train] 仓位校准周指标: "
                    f"mean={calibration_metrics['mean_score']:.6f}, "
                    f"win_rate={calibration_metrics['win_rate']:.2%}, "
                    f"min={calibration_metrics['min_score']:.6f}, "
                    f"avg_exposure={calibration_metrics['avg_exposure']:.2%}, "
                    f"active_rate={calibration_metrics['active_rate']:.2%}"
                )
        if xgb_gated_weekly_backtest_metrics:
            print(
                ">>> [Train] XGBoost 仓位过滤后非重叠回测: "
                f"mean={xgb_gated_weekly_backtest_metrics['mean_score']:.6f}, "
                f"median={xgb_gated_weekly_backtest_metrics['median_score']:.6f}, "
                f"win_rate={xgb_gated_weekly_backtest_metrics['win_rate']:.2%}, "
                f"weeks={xgb_gated_weekly_backtest_metrics['weeks']}, "
                f"risk_adj={xgb_gated_weekly_backtest_metrics['risk_adjusted_score']:.6f}, "
                f"avg_weight={xgb_gated_weekly_backtest_metrics['avg_weight_sum']:.2%}"
            )

    print("\n>>> [Train] 保存模型与预处理元数据...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(gru_model.state_dict(), os.path.join(MODEL_DIR, GRU_MODEL_FILE))
    with open(os.path.join(MODEL_DIR, XGB_MODEL_FILE), 'wb') as f:
        pickle.dump(xgb_models, f)
    with open(os.path.join(MODEL_DIR, SCALER_FILE), 'wb') as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODEL_DIR, METADATA_FILE), 'wb') as f:
        pickle.dump(
            {
                'features': FEATURES,
                'target_gru': TARGET_GRU,
                'gru_pred_feature': GRU_PRED_FEATURE,
                'target_clip_bounds': target_clip_bounds,
                'volatility_bins': volatility_bins,
                'test_start_date': None if test_start is None else str(test_start.date()),
                'validation_start_date': str(val_start.date()),
                'validation_embargo_days': int(VALIDATION_EMBARGO_DAYS),
                'weekly_backtest_anchor_mode': WEEKLY_BACKTEST_ANCHOR_MODE,
                'best_gru_val_loss': float(best_val_loss),
                'xgb_features': xgb_features,
                'xgb_group_summaries': xgb_summaries,
                'xgb_validation_metrics': xgb_validation_metrics,
                'xgb_weekly_backtest_metrics': xgb_weekly_backtest_metrics,
                'xgb_exposure_calibration': xgb_exposure_calibration,
                'xgb_gated_validation_metrics': xgb_gated_validation_metrics,
                'xgb_gated_weekly_backtest_metrics': xgb_gated_weekly_backtest_metrics,
                'portfolio_weight_mode': PORTFOLIO_WEIGHT_MODE,
                'portfolio_use_validation_exposure_filter': PORTFOLIO_USE_VALIDATION_EXPOSURE_FILTER,
            },
            f,
        )

    print(f">>> [Train] 训练完成，模型已保存到 {MODEL_DIR}")


if __name__ == "__main__":
    train_data_path = os.path.join(DATA_DIR, TRAIN_FILE)
    train_pipeline(train_data_path)
