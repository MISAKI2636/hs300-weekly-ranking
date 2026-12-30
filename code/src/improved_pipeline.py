from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from feature_scaler import transform_with_saved_scaler
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

if __name__ == "__main__":
    # Keep joblib artifacts importable outside the script entry point.
    sys.modules.setdefault("improved_pipeline", sys.modules[__name__])

try:
    from config import config as project_config
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent))
    from config import config as project_config

try:
    from data_provider import PRICE_COLUMNS, get_data_provider, normalize_stock_code
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent))
    from data_provider import PRICE_COLUMNS, get_data_provider, normalize_stock_code


PIPELINE_CONFIG = dict(project_config.get("improved_pipeline", {}))
EPS = 1e-12
WEIGHT_QUANT = Decimal("0.0000000001")
TARGET_COL = "target_open_t1_to_t5"
RANK_TARGET_COL = "target_rank_pct"
TOP_LABEL_COL = "target_top10"
GATE_LABEL_COL = "target_precision_gate"
FUTURE_DRAWDOWN_COL = "target_future_max_drawdown"
POSITIVE_LABEL_COL = "target_positive"
STAGE1_SCORE_COL = "stage1_score"
STAGE1_RAW_SCORE_COL = "stage1_score_raw"
DATE_COL = "日期"
STOCK_COL = "股票代码"

BLEND_CONFIGS: Dict[str, Dict[str, float]] = {
    "stage1_stacked_balanced": {"stage1_score": 0.25, "pred_rank": 0.30, "pred_pos": 0.20, "pred_reg": 0.10, "pred_gate": 0.15},
    "stage1_rank_gate": {"stage1_score": 0.30, "pred_rank": 0.45, "pred_pos": 0.00, "pred_reg": 0.00, "pred_gate": 0.25},
    "stage1_pos_gate": {"stage1_score": 0.30, "pred_rank": 0.00, "pred_pos": 0.35, "pred_reg": 0.00, "pred_gate": 0.35},
    "stage2_balanced": {"pred_rank": 0.35, "pred_pos": 0.25, "pred_reg": 0.20, "pred_gate": 0.20},
    "rank_gate": {"pred_rank": 0.60, "pred_pos": 0.00, "pred_reg": 0.00, "pred_gate": 0.40},
    "rank_pos_return": {"pred_rank": 0.50, "pred_pos": 0.30, "pred_reg": 0.20, "pred_gate": 0.00},
    "gate_pos": {"pred_rank": 0.00, "pred_pos": 0.50, "pred_reg": 0.00, "pred_gate": 0.50},
    "blend_equal": {"pred_rank": 0.25, "pred_pos": 0.25, "pred_reg": 0.25, "pred_gate": 0.25},
    "rank_only": {"pred_rank": 1.0, "pred_pos": 0.0, "pred_reg": 0.0, "pred_gate": 0.0},
    "regression_only": {"pred_rank": 0.0, "pred_pos": 0.0, "pred_reg": 1.0, "pred_gate": 0.0},
    "positive_only": {"pred_rank": 0.0, "pred_pos": 1.0, "pred_reg": 0.0, "pred_gate": 0.0},
    "precision_gate_only": {"pred_rank": 0.0, "pred_pos": 0.0, "pred_reg": 0.0, "pred_gate": 1.0},
}

PORTFOLIO_METHODS = list(
    PIPELINE_CONFIG.get(
        "portfolio_methods",
        ["risk_adjusted_top5", "linear_positive_top5", "softmax_top5"],
    )
)

RAW_SECOND_STAGE_FEATURES = PRICE_COLUMNS[2:]
SECOND_STAGE_FEATURE_MODE = PIPELINE_CONFIG.get("second_stage_feature_mode", "lean_stage1_raw")
PORTFOLIO_SOFTMAX_TEMPERATURE = PIPELINE_CONFIG.get("portfolio_softmax_temperature", "auto")
PORTFOLIO_SOFTMAX_MIN_TEMPERATURE = float(PIPELINE_CONFIG.get("portfolio_softmax_min_temperature", 0.05))
PORTFOLIO_MAX_WEIGHT = float(PIPELINE_CONFIG.get("portfolio_max_weight", 0.35))
TRAINING_RECENCY_HALF_LIFE = float(PIPELINE_CONFIG.get("training_recency_half_life", 252.0))
TRAINING_RECENCY_MIN_WEIGHT = float(PIPELINE_CONFIG.get("training_recency_min_weight", 0.20))
XGBOOST_N_JOBS = int(PIPELINE_CONFIG.get("xgboost_n_jobs", 8))
STAGE2_MODEL_HEADS = set(PIPELINE_CONFIG.get("stage2_model_heads", ["rank", "gate"]))

# Stationary price/volume relationships generalize better across stocks than
# absolute prices and amounts, while keeping the feature matrix small enough to
# retrain weekly on an ordinary laptop.
COMPACT_ENGINEERED_FEATURES = {
    "intraday_ret", "open_to_close_ret", "overnight_ret", "close_to_open_ret",
    "high_low_range", "upper_shadow", "lower_shadow", "true_range", "atr_14",
    "volume_chg_1", "amount_chg_1", "turnover_chg_1", "price_volume_div_5",
    "macd_pct", "macd_hist_pct", "rsi_14", "kdj_rsv", "kdj_k", "kdj_d",
    "kdj_j", "boll_pos", "boll_width", "ret_20_hist_pct", "vol_20_hist_pct",
    "limit_up_flag", "limit_down_flag", "suspended_like_flag", "low_volume_flag",
    "extreme_gap_flag", "abnormal_vol_flag", "crowded_leader_score",
    "leader_laggard_ret_5_spread", "leader_reversal_stress_5",
    "market_up_leader_down_stress", "relative_strength_20",
}
for _window in [5, 10, 20]:
    COMPACT_ENGINEERED_FEATURES.update({f"close_ret_{_window}", f"open_ret_{_window}"})
for _window in [10, 20]:
    COMPACT_ENGINEERED_FEATURES.update(
        {
            f"volatility_{_window}", f"realized_vol_{_window}",
            f"volume_ratio_{_window}", f"amount_ratio_{_window}",
            f"turnover_mean_{_window}", f"ma_ratio_{_window}", f"bias_{_window}",
        }
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _rolling(
    df: pd.DataFrame,
    col: str,
    window: int,
    op: str,
    min_periods: int | None = None,
) -> pd.Series:
    if min_periods is None:
        min_periods = max(2, window // 2)
    rolled = df.groupby(STOCK_COL, sort=False)[col].rolling(window, min_periods=min_periods)
    return getattr(rolled, op)().reset_index(level=0, drop=True)


def _rolling_apply(
    df: pd.DataFrame,
    col: str,
    window: int,
    func,
    min_periods: int | None = None,
) -> pd.Series:
    if min_periods is None:
        min_periods = max(5, window // 3)
    return (
        df.groupby(STOCK_COL, sort=False)[col]
        .rolling(window, min_periods=min_periods)
        .apply(func, raw=True)
        .reset_index(level=0, drop=True)
    )


def _rolling_rank_pct(
    df: pd.DataFrame,
    col: str,
    window: int,
    min_periods: int,
) -> pd.Series:
    """Vectorized percentile rank of the current value in its trailing window."""
    return (
        df.groupby(STOCK_COL, sort=False)[col]
        .rolling(window, min_periods=min_periods)
        .rank(pct=True)
        .reset_index(level=0, drop=True)
    )


def _ewm(df: pd.DataFrame, col: str, span: int) -> pd.Series:
    return df.groupby(STOCK_COL, sort=False)[col].transform(
        lambda s: s.ewm(span=span, adjust=False, min_periods=max(2, span // 3)).mean()
    )


def _safe_zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if not np.isfinite(std) or std < EPS:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / (std + EPS)


def _last_rank_pct(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return float((x <= x[-1]).mean())


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(DATE_COL)
        .agg(
            market_ret_1=("涨跌幅", lambda s: s.mean() / 100.0),
            market_ret_median=("涨跌幅", lambda s: s.median() / 100.0),
            market_positive_ratio=("涨跌幅", lambda s: (s > 0).mean()),
            market_turnover=("换手率", "mean"),
            market_amount=("成交额", "sum"),
            market_volume=("成交量", "sum"),
            market_amplitude=("振幅", lambda s: s.mean() / 100.0),
        )
        .sort_index()
    )

    for window in [5, 10, 20]:
        market = daily["market_ret_1"]
        daily[f"market_ret_{window}"] = market.rolling(window, min_periods=2).sum()
        daily[f"market_vol_{window}"] = market.rolling(window, min_periods=2).std()
        daily[f"market_amount_chg_{window}"] = daily["market_amount"].pct_change(window)

    daily["market_state_up"] = (daily["market_ret_1"] > 0).astype(float)
    daily["market_volume_chg_1"] = daily["market_volume"].pct_change(1)
    daily = daily.replace([np.inf, -np.inf], np.nan)

    return df.merge(daily.reset_index(), on=DATE_COL, how="left")


def _mean_available(df: pd.DataFrame, columns: Sequence[str], default: float = 0.5) -> pd.Series:
    available = [col for col in columns if col in df.columns]
    if not available:
        return pd.Series(default, index=df.index, dtype=np.float64)
    return df[available].apply(pd.to_numeric, errors="coerce").mean(axis=1).fillna(default)


def add_factor_attention_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cheap cross-sectional mixture-of-factors with market-regime gates.

    This is attention-like rather than an O(N^2) stock attention matrix: each
    date produces three normalized gates (momentum/reversal/defensive), and the
    gates dynamically mix stationary cross-sectional factor ranks. The tree
    ranker receives both expert outputs and the attended score.
    """
    out = df
    momentum = _mean_available(
        out,
        [
            "cs_rank_relative_strength_20", "cs_rank_close_ret_20",
            "cs_rank_close_ret_5", "cs_rank_cs_excess_mean_ret_20",
            "cs_rank_cs_excess_median_ret_5",
        ],
    ).clip(0.0, 1.0)
    short_term_rank = _mean_available(out, ["cs_rank_close_ret_5", "cs_rank_open_ret_5"])
    reversal = (1.0 - short_term_rank).clip(0.0, 1.0)
    volatility_rank = _mean_available(out, ["cs_rank_volatility_10", "cs_rank_volatility_20"])
    liquidity = _mean_available(out, ["cs_rank_log_amount", "cs_rank_volume_ratio_20"])
    defensive = (0.70 * (1.0 - volatility_rank) + 0.30 * liquidity).clip(0.0, 1.0)

    market_ret20 = pd.to_numeric(
        out.get("market_ret_20", pd.Series(0.0, index=out.index)), errors="coerce"
    ).fillna(0.0)
    market_vol20 = pd.to_numeric(
        out.get("market_vol_20", pd.Series(0.015, index=out.index)), errors="coerce"
    ).fillna(0.015).abs()
    breadth = pd.to_numeric(
        out.get("market_positive_ratio", pd.Series(0.5, index=out.index)), errors="coerce"
    ).fillna(0.5).clip(0.0, 1.0)
    trend_strength = np.tanh(market_ret20.abs() / (market_vol20 * np.sqrt(20.0) + EPS)).clip(0.0, 1.0)
    volatility_stress = ((market_vol20 - 0.012) / 0.018).clip(0.0, 1.0)

    raw_momentum_gate = 0.35 + 1.25 * trend_strength * (0.5 + breadth)
    raw_reversal_gate = 0.35 + 1.10 * (1.0 - trend_strength) * (1.1 - 0.4 * volatility_stress)
    raw_defensive_gate = 0.35 + 1.35 * volatility_stress + 0.45 * (1.0 - breadth)
    gate_sum = raw_momentum_gate + raw_reversal_gate + raw_defensive_gate + EPS
    momentum_gate = raw_momentum_gate / gate_sum
    reversal_gate = raw_reversal_gate / gate_sum
    defensive_gate = raw_defensive_gate / gate_sum

    out["factor_attention_momentum"] = momentum
    out["factor_attention_reversal"] = reversal
    out["factor_attention_defensive"] = defensive
    out["factor_attention_momentum_gate"] = momentum_gate
    out["factor_attention_reversal_gate"] = reversal_gate
    out["factor_attention_defensive_gate"] = defensive_gate
    out["factor_attention_trend_strength"] = trend_strength
    out["factor_attention_volatility_stress"] = volatility_stress
    out["factor_attention_score"] = (
        momentum_gate * momentum + reversal_gate * reversal + defensive_gate * defensive
    ).clip(0.0, 1.0)
    out["factor_attention_expert_dispersion"] = pd.concat(
        [momentum, reversal, defensive], axis=1
    ).std(axis=1, ddof=0)
    return out


def add_optional_sentiment(df: pd.DataFrame, provider) -> pd.DataFrame:
    sentiment = provider.load_optional_sentiment()
    expected_cols = [
        "positive_count",
        "negative_count",
        "news_count",
        "sentiment_score_mean",
        "sentiment_score_std",
    ]
    if sentiment.empty:
        for col in expected_cols:
            df[f"news_lag1_{col}"] = 0.0
        return df

    keep_cols = [c for c in expected_cols if c in sentiment.columns]
    if not keep_cols:
        for col in expected_cols:
            df[f"news_lag1_{col}"] = 0.0
        return df

    sentiment = sentiment[[STOCK_COL, DATE_COL] + keep_cols].sort_values([STOCK_COL, DATE_COL])
    for col in keep_cols:
        sentiment[f"news_lag1_{col}"] = sentiment.groupby(STOCK_COL, sort=False)[col].shift(1)

    lag_cols = [f"news_lag1_{c}" for c in keep_cols]
    df = df.merge(sentiment[[STOCK_COL, DATE_COL] + lag_cols], on=[STOCK_COL, DATE_COL], how="left")
    for col in expected_cols:
        lag_col = f"news_lag1_{col}"
        if lag_col not in df.columns:
            df[lag_col] = 0.0
        df[lag_col] = df[lag_col].fillna(0.0)
    return df


def _read_optional_csv(path_candidates: Sequence[Path]) -> pd.DataFrame:
    for path in path_candidates:
        if path.exists():
            return pd.read_csv(path, dtype=str)
    return pd.DataFrame()


def _pick_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _keyword_flag(series: pd.Series, keywords: Sequence[str]) -> pd.Series:
    text = series.fillna("").astype(str)
    flag = pd.Series(False, index=series.index)
    for keyword in keywords:
        flag = flag | text.str.contains(keyword, regex=False)
    return flag.astype(float)


def add_optional_event_overlay(df: pd.DataFrame, provider) -> pd.DataFrame:
    out = df.copy()
    event_cols = {
        "stage1_event_global_risk": ["global_external_risk", "external_risk", "risk", "外盘风险"],
        "stage1_event_us_tech_risk": ["us_tech_risk", "nasdaq_risk", "sox_risk", "美股科技风险"],
        "stage1_event_healthcare_boost": ["healthcare_boost", "medical_boost", "healthcare_policy", "医疗利好"],
        "stage1_event_tech_penalty": ["tech_penalty", "technology_penalty", "科技惩罚"],
    }
    for col in event_cols:
        out[col] = 0.0

    data_path = Path(getattr(provider, "data_path", "./data"))
    configured_event = Path(str(project_config.get("event_overlay_path", data_path / "market_event_overlay.csv")))
    event_df = _read_optional_csv([configured_event, data_path / "market_event_overlay.csv", data_path / "event_overlay.csv"])
    if not event_df.empty:
        date_col = _pick_column(event_df, [DATE_COL, "date", "trade_date", "datetime"])
        start_col = _pick_column(event_df, ["start_date", "开始日期", "start"])
        end_col = _pick_column(event_df, ["end_date", "结束日期", "end"])
        if start_col is not None:
            available_dates = pd.Series(pd.to_datetime(out[DATE_COL], errors="coerce").dropna().dt.normalize().unique())
            rows = []
            for _, row in event_df.iterrows():
                start = pd.to_datetime(row.get(start_col), errors="coerce")
                end = pd.to_datetime(row.get(end_col), errors="coerce") if end_col is not None else start
                if pd.isna(start):
                    continue
                if pd.isna(end):
                    end = start
                active_dates = available_dates[(available_dates >= start.normalize()) & (available_dates <= end.normalize())]
                for date in active_dates:
                    item = {DATE_COL: pd.Timestamp(date).normalize()}
                    for out_col, aliases in event_cols.items():
                        source_col = _pick_column(event_df, aliases + [out_col])
                        item[out_col] = pd.to_numeric(pd.Series([row.get(source_col)]), errors="coerce").iloc[0] if source_col else 0.0
                    rows.append(item)
            normalized = pd.DataFrame(rows)
            if not normalized.empty:
                normalized = normalized.groupby(DATE_COL, as_index=False).max(numeric_only=True)
                out = out.drop(columns=list(event_cols), errors="ignore").merge(normalized, on=DATE_COL, how="left")
                for col in event_cols:
                    out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
        elif date_col is not None:
            normalized = pd.DataFrame({DATE_COL: pd.to_datetime(event_df[date_col], errors="coerce").dt.normalize()})
            for out_col, aliases in event_cols.items():
                source_col = _pick_column(event_df, aliases + [out_col])
                normalized[out_col] = pd.to_numeric(event_df[source_col], errors="coerce") if source_col else 0.0
            normalized = normalized.dropna(subset=[DATE_COL]).drop_duplicates(subset=[DATE_COL], keep="last")
            out = out.drop(columns=list(event_cols), errors="ignore").merge(normalized, on=DATE_COL, how="left")
            for col in event_cols:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)

    sector_cols = ["stage1_sector_healthcare", "stage1_sector_technology"]
    for col in sector_cols:
        out[col] = 0.0

    configured_sector = Path(str(project_config.get("sector_map_path", data_path / "sector_map.csv")))
    sector_df = _read_optional_csv([configured_sector, data_path / "sector_map.csv", data_path / "industry_map.csv"])
    if sector_df.empty:
        sector_df = provider.load_hs300_stocks()
    if not sector_df.empty:
        code_col = _pick_column(sector_df, [STOCK_COL, "stock_id", "code", "symbol", "纯代码", "ts_code", "con_code"])
        name_col = _pick_column(sector_df, ["sector", "industry", "申万行业", "中信行业", "name", "code_name"])
        health_col = _pick_column(sector_df, ["is_healthcare", "healthcare", "medical", "医疗"])
        tech_col = _pick_column(sector_df, ["is_technology", "technology", "tech", "科技"])
        if code_col is not None:
            code_series = sector_df[code_col].astype(str).str.replace(r"\.(SH|SZ)$", "", regex=True)
            sector = pd.DataFrame({STOCK_COL: normalize_stock_code(code_series)})
            if health_col:
                sector["stage1_sector_healthcare"] = pd.to_numeric(sector_df[health_col], errors="coerce").fillna(0.0)
            elif name_col:
                sector["stage1_sector_healthcare"] = _keyword_flag(
                    sector_df[name_col],
                    ["医", "药", "生物", "医疗", "健康", "疫苗", "中药"],
                )
            else:
                sector["stage1_sector_healthcare"] = 0.0
            if tech_col:
                sector["stage1_sector_technology"] = pd.to_numeric(sector_df[tech_col], errors="coerce").fillna(0.0)
            elif name_col:
                sector["stage1_sector_technology"] = _keyword_flag(
                    sector_df[name_col],
                    ["科技", "半导体", "芯", "光电", "电子", "信息", "软件", "通信", "计算机"],
                )
            else:
                sector["stage1_sector_technology"] = 0.0
            sector = sector.drop_duplicates(subset=[STOCK_COL], keep="last")
            out = out.drop(columns=sector_cols, errors="ignore").merge(sector, on=STOCK_COL, how="left")
            for col in sector_cols:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)

    return out


def engineer_features(
    raw_df: pd.DataFrame,
    provider,
    gate_rank_pct: float = 0.75,
    gate_max_drawdown: float = 0.03,
) -> Tuple[pd.DataFrame, List[str]]:
    df = raw_df.copy()
    df = df.sort_values([STOCK_COL, DATE_COL]).reset_index(drop=True)

    numeric_cols = PRICE_COLUMNS[2:]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["成交量", "成交额", "换手率", "涨跌幅"]:
        df[col] = df[col].fillna(0.0)

    g = df.groupby(STOCK_COL, sort=False)
    df["prev_close"] = g["收盘"].shift(1)
    df["log_close"] = np.log(df["收盘"].clip(lower=EPS))
    df["log_volume"] = np.log1p(df["成交量"].clip(lower=0))
    df["log_amount"] = np.log1p(df["成交额"].clip(lower=0))

    df["intraday_ret"] = df["收盘"] / (df["开盘"] + EPS) - 1.0
    df["open_to_close_ret"] = df["intraday_ret"]
    df["overnight_ret"] = df["开盘"] / (df["prev_close"] + EPS) - 1.0
    df["close_to_open_ret"] = df["overnight_ret"]
    df["high_low_range"] = (df["最高"] - df["最低"]) / (df["prev_close"].abs() + EPS)
    df["upper_shadow"] = (df["最高"] - np.maximum(df["开盘"], df["收盘"])) / (df["开盘"].abs() + EPS)
    df["lower_shadow"] = (np.minimum(df["开盘"], df["收盘"]) - df["最低"]) / (df["开盘"].abs() + EPS)

    for window in [5, 10, 20]:
        df[f"close_ret_{window}"] = g["收盘"].pct_change(periods=window, fill_method=None)
        df[f"open_ret_{window}"] = g["开盘"].pct_change(periods=window, fill_method=None)

    tr = np.maximum.reduce(
        [
            (df["最高"] - df["最低"]).abs().to_numpy(),
            (df["最高"] - df["prev_close"]).abs().to_numpy(),
            (df["最低"] - df["prev_close"]).abs().to_numpy(),
        ]
    )
    df["true_range"] = tr / (df["prev_close"].abs() + EPS)

    df["_close_ret_5_sq"] = df["close_ret_5"].pow(2)
    for window in [10, 20]:
        df[f"volatility_{window}"] = _rolling(df, "close_ret_5", window, "std")
        df[f"realized_vol_{window}"] = np.sqrt(
            _rolling(df, "_close_ret_5_sq", window, "sum", min_periods=max(2, window // 2)).clip(lower=0.0)
        )
        df[f"volume_mean_{window}"] = _rolling(df, "成交量", window, "mean")
        df[f"volume_std_{window}"] = _rolling(df, "成交量", window, "std")
        df[f"volume_ratio_{window}"] = df["成交量"] / (df[f"volume_mean_{window}"] + EPS)
        df[f"amount_mean_{window}"] = _rolling(df, "成交额", window, "mean")
        df[f"amount_ratio_{window}"] = df["成交额"] / (df[f"amount_mean_{window}"] + EPS)
        df[f"turnover_mean_{window}"] = _rolling(df, "换手率", window, "mean")
        df[f"ma_{window}"] = _rolling(df, "收盘", window, "mean")
        df[f"ma_ratio_{window}"] = df["收盘"] / (df[f"ma_{window}"] + EPS) - 1.0
        df[f"bias_{window}"] = (df["收盘"] - df[f"ma_{window}"]) / (df[f"ma_{window}"] + EPS)

    df["atr_14"] = _rolling(df, "true_range", 14, "mean")
    df["volume_chg_1"] = g["成交量"].pct_change(periods=1, fill_method=None)
    df["amount_chg_1"] = g["成交额"].pct_change(periods=1, fill_method=None)
    df["turnover_chg_1"] = g["换手率"].pct_change(periods=1, fill_method=None)
    df["price_volume_div_5"] = df["close_ret_5"] - _rolling(df, "volume_chg_1", 5, "mean", min_periods=2)

    df["ema_12"] = _ewm(df, "收盘", 12)
    df["ema_26"] = _ewm(df, "收盘", 26)
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df.groupby(STOCK_COL, sort=False)["macd"].transform(
        lambda s: s.ewm(span=9, adjust=False, min_periods=3).mean()
    )
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_pct"] = df["macd"] / (df["收盘"].abs() + EPS)
    df["macd_hist_pct"] = df["macd_hist"] / (df["收盘"].abs() + EPS)

    delta = g["收盘"].diff()
    df["rsi_gain"] = delta.clip(lower=0)
    df["rsi_loss"] = (-delta.clip(upper=0))
    avg_gain = _rolling(df, "rsi_gain", 14, "mean")
    avg_loss = _rolling(df, "rsi_loss", 14, "mean")
    rs = avg_gain / (avg_loss + EPS)
    df["rsi_14"] = 100.0 - 100.0 / (1.0 + rs)

    low_9 = _rolling(df, "最低", 9, "min", min_periods=3)
    high_9 = _rolling(df, "最高", 9, "max", min_periods=3)
    df["kdj_rsv"] = (df["收盘"] - low_9) / (high_9 - low_9 + EPS)
    df["kdj_k"] = df.groupby(STOCK_COL, sort=False)["kdj_rsv"].transform(
        lambda s: s.ewm(alpha=1 / 3, adjust=False, min_periods=3).mean()
    )
    df["kdj_d"] = df.groupby(STOCK_COL, sort=False)["kdj_k"].transform(
        lambda s: s.ewm(alpha=1 / 3, adjust=False, min_periods=3).mean()
    )
    df["kdj_j"] = 3.0 * df["kdj_k"] - 2.0 * df["kdj_d"]

    boll_mid = df["ma_20"]
    boll_std = _rolling(df, "收盘", 20, "std")
    # Consolidate blocks after the rolling-feature loop. This keeps subsequent
    # column additions fast and avoids pandas fragmentation warnings.
    df = df.copy()
    df["boll_pos"] = (df["收盘"] - boll_mid) / (2.0 * boll_std + EPS)
    df["boll_width"] = (4.0 * boll_std) / (boll_mid.abs() + EPS)

    df["ret_20_hist_pct"] = _rolling_rank_pct(df, "close_ret_20", 120, min_periods=20)
    df["vol_20_hist_pct"] = _rolling_rank_pct(df, "volatility_20", 120, min_periods=20)
    df = df.drop(columns=["_close_ret_5_sq"])

    df["limit_up_flag"] = (df["涨跌幅"] >= 9.5).astype(float)
    df["limit_down_flag"] = (df["涨跌幅"] <= -9.5).astype(float)
    df["suspended_like_flag"] = ((df["成交量"] <= 0) | (df["成交额"] <= 0)).astype(float)
    df["low_volume_flag"] = (df["volume_ratio_20"] < 0.2).astype(float)
    df["extreme_gap_flag"] = (df["overnight_ret"].abs() > 0.06).astype(float)
    df["abnormal_vol_flag"] = (df["volatility_10"] > 2.5 * df["volatility_20"]).astype(float)

    df = add_market_features(df)
    for window in [5, 10, 20]:
        market_col = f"market_ret_{window}"
        if market_col in df.columns and f"close_ret_{window}" in df.columns:
            df[f"relative_ret_{window}"] = df[f"close_ret_{window}"] - df[market_col]
    df["relative_strength_20"] = df["close_ret_20"] - df["market_ret_20"]
    extra_cross_cols: List[str] = []
    for window in [5, 10, 20]:
        ret_col = f"close_ret_{window}"
        if ret_col in df.columns:
            mean_col = f"cs_excess_mean_ret_{window}"
            median_col = f"cs_excess_median_ret_{window}"
            df[mean_col] = df[ret_col] - df.groupby(DATE_COL)[ret_col].transform("mean")
            df[median_col] = df[ret_col] - df.groupby(DATE_COL)[ret_col].transform("median")
            extra_cross_cols.extend([mean_col, median_col])

    cross_cols = [
        "close_ret_5",
        "close_ret_10",
        "close_ret_20",
        "open_ret_5",
        "volatility_10",
        "volatility_20",
        "volume_ratio_20",
        "amount_ratio_20",
        "换手率",
        "ma_ratio_20",
        "rsi_14",
        "relative_strength_20",
    ] + extra_cross_cols
    for col in cross_cols:
        if col in df.columns:
            df[f"cs_rank_{col}"] = df.groupby(DATE_COL)[col].rank(pct=True)
            df[f"cs_z_{col}"] = df.groupby(DATE_COL)[col].transform(_safe_zscore)

    for col in ["log_amount", "log_volume"]:
        if col in df.columns:
            df[f"cs_rank_{col}"] = df.groupby(DATE_COL)[col].rank(pct=True)
            df[f"cs_z_{col}"] = df.groupby(DATE_COL)[col].transform(_safe_zscore)

    crowded_parts = []
    crowded_weight_sum = 0.0
    for col, weight in [
        ("cs_rank_close_ret_20", 0.30),
        ("cs_rank_relative_strength_20", 0.30),
        ("cs_rank_log_amount", 0.25),
        ("cs_rank_volume_ratio_20", 0.15),
    ]:
        if col in df.columns:
            crowded_parts.append(weight * df[col].fillna(0.5))
            crowded_weight_sum += weight
    if crowded_parts:
        df["crowded_leader_score"] = sum(crowded_parts) / max(crowded_weight_sum, EPS)
        leader_mask = df["crowded_leader_score"] >= 0.80
        laggard_mask = df["crowded_leader_score"] <= 0.40
        for ret_col, suffix in [("close_ret_5", "5")]:
            if ret_col not in df.columns:
                continue
            leader_ret = df[ret_col].where(leader_mask)
            laggard_ret = df[ret_col].where(laggard_mask)
            leader_mean = leader_ret.groupby(df[DATE_COL], sort=False).transform("mean")
            laggard_mean = laggard_ret.groupby(df[DATE_COL], sort=False).transform("mean")
            spread_col = f"leader_laggard_ret_{suffix}_spread"
            stress_col = f"leader_reversal_stress_{suffix}"
            df[spread_col] = leader_mean - laggard_mean
            df[stress_col] = np.clip(-df[spread_col], 0.0, 0.08) / 0.08
        if "leader_reversal_stress_5" in df.columns:
            df["market_up_leader_down_stress"] = (
                (df["market_ret_1"] > 0).astype(float) * df["leader_reversal_stress_5"].fillna(0.0)
            )
    else:
        df["crowded_leader_score"] = 0.5
        df["leader_reversal_stress_5"] = 0.0
        df["market_up_leader_down_stress"] = 0.0

    df = add_factor_attention_features(df)
    df = add_optional_sentiment(df, provider)
    df = add_optional_event_overlay(df, provider)
    df = df.replace([np.inf, -np.inf], np.nan)

    df = add_labels(df, gate_rank_pct=gate_rank_pct, gate_max_drawdown=gate_max_drawdown)
    feature_cols = infer_feature_columns(df)
    return df, feature_cols


def add_labels(df: pd.DataFrame, gate_rank_pct: float = 0.75, gate_max_drawdown: float = 0.03) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby(STOCK_COL, sort=False)
    out["open_t1"] = g["开盘"].shift(-1)
    out["open_t5"] = g["开盘"].shift(-5)
    open_col = PRICE_COLUMNS[2]
    for horizon in range(2, 5):
        out[f"open_t{horizon}"] = g[open_col].shift(-horizon)
    out[TARGET_COL] = (out["open_t5"] - out["open_t1"]) / (out["open_t1"] + EPS)

    future_opens = out[[f"open_t{horizon}" for horizon in range(1, 6)]].to_numpy(dtype=np.float64)
    rel_path = future_opens / (future_opens[:, [0]] + EPS)
    running_peak = np.maximum.accumulate(rel_path, axis=1)
    path_drawdown = rel_path / (running_peak + EPS) - 1.0
    future_drawdown = np.full(len(out), np.nan, dtype=np.float64)
    valid_path = np.isfinite(path_drawdown).any(axis=1)
    future_drawdown[valid_path] = np.nanmin(path_drawdown[valid_path], axis=1)
    out[FUTURE_DRAWDOWN_COL] = future_drawdown

    labeled = out[TARGET_COL].notna()
    out.loc[labeled, RANK_TARGET_COL] = out.loc[labeled].groupby(DATE_COL)[TARGET_COL].rank(pct=True)
    desc_rank = out.loc[labeled].groupby(DATE_COL)[TARGET_COL].rank(method="first", ascending=False)
    out.loc[labeled, "target_top5"] = (desc_rank <= 5).astype(int)
    out.loc[labeled, TOP_LABEL_COL] = (desc_rank <= 10).astype(int)
    out.loc[labeled, "target_top20"] = (desc_rank <= 20).astype(int)
    out.loc[labeled, POSITIVE_LABEL_COL] = (out.loc[labeled, TARGET_COL] > 0).astype(int)
    out.loc[labeled, GATE_LABEL_COL] = (
        (out.loc[labeled, TARGET_COL] > 0)
        & (out.loc[labeled, RANK_TARGET_COL] >= gate_rank_pct)
        & (out.loc[labeled, FUTURE_DRAWDOWN_COL] >= -abs(gate_max_drawdown))
    ).astype(int)
    return out


def infer_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    二阶段树模型特征：
    使用已经工程化好的技术指标、横截面排名、市场状态、Stage1 Transformer 分数等。
    严格排除未来标签列，避免数据穿越。
    """
    exclude = {
        DATE_COL,
        STOCK_COL,

        # 未来收益与标签，必须排除
        TARGET_COL,
        RANK_TARGET_COL,
        TOP_LABEL_COL,
        GATE_LABEL_COL,
        FUTURE_DRAWDOWN_COL,
        POSITIVE_LABEL_COL,
        "target_top5",
        "target_top20",

        # 未来开盘价，必须排除
        "open_t1",
        "open_t2",
        "open_t3",
        "open_t4",
        "open_t5",

        # 临时列
        "_stock_key",
        "_candidate_order_score",
        "_candidate_rank",
        "_stage1_for_rank",
    }

    def is_stage1_feature(name: str) -> bool:
        return name == STAGE1_SCORE_COL or name == STAGE1_RAW_SCORE_COL or name.startswith("stage1_")

    def is_compact_stage1_feature(name: str) -> bool:
        direct = {
            STAGE1_SCORE_COL, STAGE1_RAW_SCORE_COL, "stage1_score_model_raw",
            "stage1_score_before_regime_adjust", "stage1_crowding_penalty",
            "stage1_external_event_penalty", "stage1_sector_event_boost",
            "stage1_transformer_available", "stage1_score_available",
            "stage1_score_missing", "stage1_rank_desc", "stage1_rank_pct",
            "stage1_score_z", "stage1_score_z_by_date",
        }
        return (
            name in direct
            or name.startswith("stage1_event_")
            or name.startswith("stage1_sector_")
            or (name.startswith("stage1_top") and name.endswith("_flag"))
        )

    def keep_for_mode(name: str) -> bool:
        mode = str(SECOND_STAGE_FEATURE_MODE)
        if mode == "engineered_plus_stage1":
            return True
        if mode == "lean_stage1_raw":
            return name in RAW_SECOND_STAGE_FEATURES or is_stage1_feature(name)
        if mode == "stage1_only":
            return is_stage1_feature(name)
        if mode == "raw_only":
            return name in RAW_SECOND_STAGE_FEATURES
        if mode == "compact_engineered_stage1":
            return (
                name in COMPACT_ENGINEERED_FEATURES
                or name.startswith("cs_rank_")
                or name.startswith("cs_excess_")
                or name.startswith("market_")
                or name.startswith("relative_ret_")
                or name.startswith("factor_attention_")
                or name.startswith("news_lag1_")
                or is_compact_stage1_feature(name)
            )
        raise ValueError(
            "unsupported improved_pipeline.second_stage_feature_mode: "
            f"{SECOND_STAGE_FEATURE_MODE}"
        )

    feature_cols = []
    for col in df.columns:
        if col in exclude:
            continue
        if col.startswith("target_"):
            continue
        if col.startswith("open_t"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and keep_for_mode(col):
            feature_cols.append(col)

    if not feature_cols:
        raise ValueError(
            "second-stage feature set is empty; check improved_pipeline.second_stage_feature_mode"
        )

    return feature_cols


def build_walk_forward_folds(
    dates: Iterable[pd.Timestamp],
    n_folds: int,
    val_window: int,
    min_train_days: int,
    embargo_days: int = 5,
    fold_step: int | None = None,
) -> List[Tuple[List[pd.Timestamp], List[pd.Timestamp]]]:
    unique_dates = sorted(pd.to_datetime(pd.Series(list(dates)).dropna().unique()))
    if fold_step is None:
        fold_step = val_window
    if len(unique_dates) <= min_train_days + embargo_days + val_window:
        raise ValueError("not enough labeled dates for walk-forward validation")

    total_span = (n_folds - 1) * fold_step + val_window
    first_val_idx = max(min_train_days + embargo_days, len(unique_dates) - total_span)
    folds = []
    for fold_idx in range(n_folds):
        start = first_val_idx + fold_idx * fold_step
        end = min(start + val_window, len(unique_dates))
        if end - start < max(5, val_window // 2):
            continue
        train_end = max(0, start - embargo_days)
        train_dates = unique_dates[:train_end]
        val_dates = unique_dates[start:end]
        if len(train_dates) >= min_train_days and len(val_dates) > 0:
            folds.append((train_dates, val_dates))
    if not folds:
        raise ValueError("walk-forward fold construction produced no folds")
    return folds


@dataclass
class StockTreeBundle:
    reg_model: object
    pos_model: object
    gate_model: object
    rank_model: object
    feature_cols: List[str]
    train_rows: int


@dataclass
class ModelBundle:
    backend: str
    reg_model: object
    pos_model: object
    gate_model: object
    rank_model: object
    feature_cols: List[str]
    params: Dict[str, object]
    stock_models: Dict[str, StockTreeBundle] | None = None


class ConstantRegressionModel:
    def __init__(self, value: float):
        self.value = float(value) if np.isfinite(value) else 0.0

    def predict(self, x):
        return np.full(len(x), self.value, dtype=np.float64)


class ConstantProbabilityModel:
    def __init__(self, positive_probability: float):
        self.positive_probability = float(np.clip(positive_probability, 0.0, 1.0))

    def predict_proba(self, x):
        n = len(x)
        pos = np.full(n, self.positive_probability, dtype=np.float64)
        return np.column_stack([1.0 - pos, pos])

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


for _artifact_class in [StockTreeBundle, ModelBundle, ConstantRegressionModel, ConstantProbabilityModel]:
    _artifact_class.__module__ = "improved_pipeline"


def _fit_classifier_or_constant(model, x, y, sample_weight=None):
    y_array = np.asarray(y, dtype=int)
    if len(np.unique(y_array)) < 2:
        return ConstantProbabilityModel(float(y_array.mean()) if len(y_array) else 0.0)
    model.fit(x, y_array, sample_weight=sample_weight)
    return model


def _fit_regressor_or_constant(model, x, y, sample_weight=None):
    y_array = np.asarray(y, dtype=np.float64)
    y_array = y_array[np.isfinite(y_array)]
    if len(y_array) < 2 or float(np.nanstd(y_array)) < EPS:
        return ConstantRegressionModel(float(np.nanmean(y_array)) if len(y_array) else 0.0)
    model.fit(x, y, sample_weight=sample_weight)
    return model


def _prepare_x(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Prepare feature matrix for Stage2 model inference.

    Replaces inf with NaN, then fills all remaining NaN with 0.0 so that
    tree-based models (XGBoost/LGBM) never receive partial-NaN inputs.
    This prevents pred_rank / pred_reg / pred_pos / pred_gate from
    inheriting NaN when stage1-derived features are missing for some stocks.
    """
    x = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    x = x.fillna(0.0)
    return x.astype(np.float32)


def _sample_weight(train_df: pd.DataFrame) -> np.ndarray:
    weights = np.ones(len(train_df), dtype=np.float32)
    if "target_top5" in train_df.columns:
        weights += 3.0 * train_df["target_top5"].fillna(0).to_numpy(dtype=np.float32)
    if TOP_LABEL_COL in train_df.columns:
        weights += 1.0 * train_df[TOP_LABEL_COL].fillna(0).to_numpy(dtype=np.float32)
    weights += 0.25 * np.abs(train_df[RANK_TARGET_COL].fillna(0.5).to_numpy(dtype=np.float32) - 0.5)
    if TRAINING_RECENCY_HALF_LIFE > 0 and DATE_COL in train_df.columns:
        dates = pd.to_datetime(train_df[DATE_COL], errors="coerce")
        age_days = (dates.max() - dates).dt.days.fillna(0).clip(lower=0).to_numpy(dtype=np.float32)
        recency = np.power(0.5, age_days / TRAINING_RECENCY_HALF_LIFE)
        recency = np.clip(recency, TRAINING_RECENCY_MIN_WEIGHT, 1.0)
        weights *= recency.astype(np.float32)
    return weights


def _rank_group_weights(rank_df: pd.DataFrame) -> np.ndarray:
    group_dates = pd.Series(rank_df[DATE_COL].drop_duplicates().sort_values().to_numpy())
    if group_dates.empty or TRAINING_RECENCY_HALF_LIFE <= 0:
        return np.ones(len(group_dates), dtype=np.float32)
    age_days = (group_dates.max() - group_dates).dt.days.clip(lower=0).to_numpy(dtype=np.float32)
    weights = np.power(0.5, age_days / TRAINING_RECENCY_HALF_LIFE)
    return np.clip(weights, TRAINING_RECENCY_MIN_WEIGHT, 1.0).astype(np.float32)


def _rank_relevance_labels(rank_percentile: pd.Series) -> np.ndarray:
    """Map cross-sectional percentile to XGBoost/LightGBM relevance grades.

    Grades are intentionally denser near the top because the deliverable holds
    at most five names, not an accurately ordered bottom half of the universe.
    """
    rank = pd.to_numeric(rank_percentile, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return np.select(
        [rank >= 0.98, rank >= 0.95, rank >= 0.90, rank >= 0.75, rank >= 0.50],
        [5, 4, 3, 2, 1],
        default=0,
    ).astype(np.int32)


def fit_model_bundle(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    backend: str,
    seed: int,
    max_iter: int,
) -> ModelBundle:
    train_df = train_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL, POSITIVE_LABEL_COL, GATE_LABEL_COL]).copy()
    x = _prepare_x(train_df, feature_cols)
    y_reg = train_df[TARGET_COL].astype(np.float32)
    y_rank = train_df[RANK_TARGET_COL].astype(np.float32)
    y_pos = train_df[POSITIVE_LABEL_COL].astype(int)
    y_gate = train_df[GATE_LABEL_COL].astype(int)
    weights = _sample_weight(train_df)

    if backend in {"auto", "xgboost"}:
        try:
            import xgboost as xgb  # type: ignore

            reg_model = xgb.XGBRegressor(
                objective="reg:squarederror",
                n_estimators=max_iter,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=3.0,
                random_state=seed,
                n_jobs=XGBOOST_N_JOBS,
                tree_method="hist",
            )
            def make_xgb_classifier(offset: int):
                return xgb.XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=max_iter,
                    max_depth=3,
                    learning_rate=0.04,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=3.0,
                    random_state=seed + offset,
                    n_jobs=XGBOOST_N_JOBS,
                    tree_method="hist",
                )

            pos_model = make_xgb_classifier(11)
            gate_model = make_xgb_classifier(17)
            rank_df = train_df.sort_values(DATE_COL).copy()
            rank_x = _prepare_x(rank_df, feature_cols)
            rank_y = _rank_relevance_labels(rank_df[RANK_TARGET_COL])
            rank_groups = rank_df.groupby(DATE_COL, sort=False).size().to_numpy()
            rank_model = xgb.XGBRanker(
                objective="rank:pairwise",
                eval_metric="ndcg@5",
                n_estimators=max_iter,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=3.0,
                random_state=seed,
                n_jobs=XGBOOST_N_JOBS,
                tree_method="hist",
            )
            if "reg" in STAGE2_MODEL_HEADS:
                reg_model.fit(x, y_reg, sample_weight=weights)
            else:
                reg_model = ConstantRegressionModel(float(y_reg.mean()))
            if "pos" in STAGE2_MODEL_HEADS:
                pos_model = _fit_classifier_or_constant(pos_model, x, y_pos, sample_weight=weights)
            else:
                pos_model = ConstantProbabilityModel(float(y_pos.mean()))
            if "gate" in STAGE2_MODEL_HEADS:
                gate_model = _fit_classifier_or_constant(gate_model, x, y_gate, sample_weight=weights)
            else:
                gate_model = ConstantProbabilityModel(float(y_gate.mean()))
            if "rank" in STAGE2_MODEL_HEADS:
                rank_model.fit(
                    rank_x,
                    rank_y,
                    group=rank_groups,
                    sample_weight=_rank_group_weights(rank_df),
                )
            else:
                rank_model = ConstantRegressionModel(float(rank_y.mean()))
            return ModelBundle(
                backend="xgboost",
                reg_model=reg_model,
                pos_model=pos_model,
                gate_model=gate_model,
                rank_model=rank_model,
                feature_cols=feature_cols,
                params={
                    "max_iter": max_iter,
                    "seed": seed,
                    "gate_label": GATE_LABEL_COL,
                    "backend": "xgboost",
                    "feature_mode": SECOND_STAGE_FEATURE_MODE,
                    "model_heads": sorted(STAGE2_MODEL_HEADS),
                    "per_stock_tree_count": 0,
                },
            )
        except Exception as exc:
            if backend == "xgboost":
                raise
            print(f"XGBoost unavailable or failed ({exc}); trying the next backend.")

    if backend in {"auto", "lightgbm"}:
        try:
            import lightgbm as lgb  # type: ignore

            reg_model = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=max_iter,
                learning_rate=0.035,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=3.0,
                random_state=seed,
                n_jobs=-1,
                verbosity=-1,
            )
            pos_model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=max_iter,
                learning_rate=0.035,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=3.0,
                random_state=seed + 11,
                n_jobs=-1,
                verbosity=-1,
            )
            gate_model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=max_iter,
                learning_rate=0.035,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=3.0,
                random_state=seed + 17,
                n_jobs=-1,
                verbosity=-1,
            )
            rank_df = train_df.sort_values(DATE_COL).copy()
            rank_x = _prepare_x(rank_df, feature_cols)
            rank_y = _rank_relevance_labels(rank_df[RANK_TARGET_COL])
            rank_groups = rank_df.groupby(DATE_COL, sort=False).size().to_numpy()
            rank_model = lgb.LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                n_estimators=max_iter,
                learning_rate=0.035,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=3.0,
                random_state=seed,
                n_jobs=-1,
                verbosity=-1,
            )
            reg_model.fit(x, y_reg, sample_weight=weights)
            pos_model = _fit_classifier_or_constant(pos_model, x, y_pos, sample_weight=weights)
            gate_model = _fit_classifier_or_constant(gate_model, x, y_gate, sample_weight=weights)
            rank_model.fit(rank_x, rank_y, group=rank_groups)
            return ModelBundle(
                backend="lightgbm",
                reg_model=reg_model,
                pos_model=pos_model,
                gate_model=gate_model,
                rank_model=rank_model,
                feature_cols=feature_cols,
                params={
                    "max_iter": max_iter,
                    "seed": seed,
                    "gate_label": GATE_LABEL_COL,
                    "backend": "lightgbm",
                    "feature_mode": SECOND_STAGE_FEATURE_MODE,
                    "per_stock_tree_count": 0,
                },
            )
        except Exception as exc:
            if backend == "lightgbm":
                raise
            print(f"LightGBM unavailable or failed ({exc}); using sklearn HistGradientBoosting.")

    reg_model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.02,
        early_stopping=True,
        validation_fraction=0.12,
        random_state=seed,
    )
    rank_model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.02,
        early_stopping=True,
        validation_fraction=0.12,
        random_state=seed + 7,
    )
    pos_model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.04,
        max_iter=max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.02,
        early_stopping=True,
        validation_fraction=0.12,
        random_state=seed + 13,
        class_weight="balanced",
    )
    gate_model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.04,
        max_iter=max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.02,
        early_stopping=True,
        validation_fraction=0.12,
        random_state=seed + 19,
        class_weight="balanced",
    )

    reg_model.fit(x, y_reg, sample_weight=weights)
    rank_model.fit(x, y_rank, sample_weight=weights)
    pos_model = _fit_classifier_or_constant(pos_model, x, y_pos, sample_weight=weights)
    gate_model = _fit_classifier_or_constant(gate_model, x, y_gate, sample_weight=weights)

    return ModelBundle(
        backend="sklearn_hgb",
        reg_model=reg_model,
        pos_model=pos_model,
        gate_model=gate_model,
        rank_model=rank_model,
        feature_cols=feature_cols,
        params={
            "max_iter": max_iter,
            "seed": seed,
            "gate_label": GATE_LABEL_COL,
            "backend": "sklearn_hgb",
            "feature_mode": SECOND_STAGE_FEATURE_MODE,
            "per_stock_tree_count": 0,
        },
    )


def fit_stock_tree_bundle(
    stock_df: pd.DataFrame,
    feature_cols: List[str],
    seed: int,
    max_iter: int,
) -> StockTreeBundle:
    clean = stock_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL, POSITIVE_LABEL_COL, GATE_LABEL_COL]).copy()
    x = _prepare_x(clean, feature_cols)
    y_reg = clean[TARGET_COL].astype(np.float32)
    y_rank = clean[RANK_TARGET_COL].astype(np.float32)
    y_pos = clean[POSITIVE_LABEL_COL].astype(int)
    y_gate = clean[GATE_LABEL_COL].astype(int)
    weights = _sample_weight(clean)
    tree_iter = max(12, int(max_iter))

    reg_model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=tree_iter,
        max_leaf_nodes=15,
        min_samples_leaf=8,
        l2_regularization=0.05,
        early_stopping=False,
        random_state=seed,
    )
    rank_model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=tree_iter,
        max_leaf_nodes=15,
        min_samples_leaf=8,
        l2_regularization=0.05,
        early_stopping=False,
        random_state=seed + 7,
    )
    pos_model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.04,
        max_iter=tree_iter,
        max_leaf_nodes=15,
        min_samples_leaf=8,
        l2_regularization=0.05,
        early_stopping=False,
        random_state=seed + 13,
        class_weight="balanced",
    )
    gate_model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.04,
        max_iter=tree_iter,
        max_leaf_nodes=15,
        min_samples_leaf=8,
        l2_regularization=0.05,
        early_stopping=False,
        random_state=seed + 19,
        class_weight="balanced",
    )

    reg_model = _fit_regressor_or_constant(reg_model, x, y_reg, sample_weight=weights)
    rank_model = _fit_regressor_or_constant(rank_model, x, y_rank, sample_weight=weights)
    pos_model = _fit_classifier_or_constant(pos_model, x, y_pos, sample_weight=weights)
    gate_model = _fit_classifier_or_constant(gate_model, x, y_gate, sample_weight=weights)
    return StockTreeBundle(
        reg_model=reg_model,
        pos_model=pos_model,
        gate_model=gate_model,
        rank_model=rank_model,
        feature_cols=feature_cols,
        train_rows=len(clean),
    )


def latest_stage1_candidate_stock_ids(full_df: pd.DataFrame, candidate_size: int) -> List[str]:
    latest_date = full_df[DATE_COL].max()
    latest_df = full_df.loc[full_df[DATE_COL].eq(latest_date)].copy()
    if latest_df.empty:
        return []
    if candidate_size > 0:
        latest_df = apply_candidate_pool(latest_df, int(candidate_size))
    stage1_rank_col = STAGE1_RAW_SCORE_COL if STAGE1_RAW_SCORE_COL in latest_df.columns else STAGE1_SCORE_COL
    if stage1_rank_col in latest_df.columns:
        latest_df["_candidate_order_score"] = pd.to_numeric(latest_df[stage1_rank_col], errors="coerce")
        latest_df = latest_df.sort_values("_candidate_order_score", ascending=False, na_position="last")
    return normalize_stock_code(latest_df[STOCK_COL]).dropna().astype(str).drop_duplicates().tolist()


def fit_per_stock_tree_models(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    candidate_stock_ids: Sequence[str],
    seed: int,
    max_iter: int,
    min_samples: int,
    max_models: int,
) -> Dict[str, StockTreeBundle]:
    if not candidate_stock_ids:
        return {}
    ordered = normalize_stock_code(pd.Series(list(candidate_stock_ids), dtype=str)).dropna().astype(str).tolist()
    seen: set[str] = set()
    ordered = [sid for sid in ordered if not (sid in seen or seen.add(sid))]
    if max_models > 0:
        ordered = ordered[:max_models]
    wanted = set(ordered)
    if not wanted:
        return {}

    work = train_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL, POSITIVE_LABEL_COL, GATE_LABEL_COL]).copy()
    work["_stock_key"] = normalize_stock_code(work[STOCK_COL])
    work = work.loc[work["_stock_key"].isin(wanted)].copy()
    models: Dict[str, StockTreeBundle] = {}
    skipped_small = 0
    for offset, stock_id in enumerate(ordered):
        stock_df = work.loc[work["_stock_key"].eq(stock_id)].copy()
        if len(stock_df) < min_samples:
            skipped_small += 1
            continue
        try:
            models[stock_id] = fit_stock_tree_bundle(
                stock_df=stock_df,
                feature_cols=feature_cols,
                seed=seed + 1009 + offset,
                max_iter=max_iter,
            )
        except Exception as exc:
            print(f"Per-stock tree skipped for {stock_id}: {exc}")
    if skipped_small:
        print(f"Per-stock tree skipped {skipped_small} candidate(s) with fewer than {min_samples} samples.")
    return models


def _predict_probability(model, x) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return np.asarray(model.predict(x), dtype=np.float64)


def add_model_predictions(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    x = _prepare_x(out, bundle.feature_cols)
    out["pred_reg"] = bundle.reg_model.predict(x)
    out["pred_rank"] = bundle.rank_model.predict(x)
    out["pred_pos"] = _predict_probability(bundle.pos_model, x)
    out["pred_gate"] = _predict_probability(bundle.gate_model, x)
    out["used_stock_tree"] = 0.0
    out["stock_tree_train_rows"] = np.nan

    stock_models = getattr(bundle, "stock_models", None) or {}
    if stock_models:
        stock_keys = normalize_stock_code(out[STOCK_COL])
        for stock_id, stock_bundle in stock_models.items():
            mask = stock_keys.eq(stock_id)
            if not bool(mask.any()):
                continue
            sx = _prepare_x(out.loc[mask], stock_bundle.feature_cols)
            out.loc[mask, "pred_reg"] = stock_bundle.reg_model.predict(sx)
            out.loc[mask, "pred_rank"] = stock_bundle.rank_model.predict(sx)
            out.loc[mask, "pred_pos"] = _predict_probability(stock_bundle.pos_model, sx)
            out.loc[mask, "pred_gate"] = _predict_probability(stock_bundle.gate_model, sx)
            out.loc[mask, "used_stock_tree"] = 1.0
            out.loc[mask, "stock_tree_train_rows"] = float(stock_bundle.train_rows)
    out["pred_rank"] = out["pred_rank"].clip(0.0, 1.0)
    out["pred_pos"] = out["pred_pos"].clip(0.0, 1.0)
    out["pred_gate"] = out["pred_gate"].clip(0.0, 1.0)
    # Fill NaN predictions with neutral defaults.
    # NaN can arise when stage1-derived features are missing for some stocks,
    # even after _prepare_x fills NaN features with 0.0 (e.g. constant models
    # on edge-case inputs). Default of 0.5 preserves blending neutrality.
    out["pred_rank"] = out["pred_rank"].fillna(0.5)
    out["pred_reg"] = out["pred_reg"].fillna(0.0)
    out["pred_pos"] = out["pred_pos"].fillna(0.5)
    out["pred_gate"] = out["pred_gate"].fillna(0.5)
    out["pred_cls"] = out["pred_pos"]
    return out


def add_blend_score(pred_df: pd.DataFrame, blend: Dict[str, float]) -> pd.DataFrame:
    out = pred_df.copy()
    score = np.zeros(len(out), dtype=np.float64)
    for col, weight in blend.items():
        if abs(weight) < EPS:
            continue
        if col not in out.columns:
            continue
        z = out.groupby(DATE_COL)[col].transform(_safe_zscore)
        score += weight * z.to_numpy(dtype=np.float64)
    out["score"] = score
    return out


def load_blacklist(path: str | Path | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame(columns=["stock_id", "mode", "penalty", "reason"])
    blacklist_path = Path(path)
    if not blacklist_path.exists():
        return pd.DataFrame(columns=["stock_id", "mode", "penalty", "reason"])
    rules = pd.read_csv(blacklist_path, dtype={"stock_id": str})
    if "stock_id" not in rules.columns:
        raise ValueError(f"blacklist missing stock_id column: {blacklist_path}")
    if "mode" not in rules.columns:
        rules["mode"] = "soft"
    if "penalty" not in rules.columns:
        rules["penalty"] = 0.0
    if "reason" not in rules.columns:
        rules["reason"] = ""
    rules = rules[["stock_id", "mode", "penalty", "reason"]].copy()
    rules["stock_id"] = normalize_stock_code(rules["stock_id"])
    rules["mode"] = rules["mode"].fillna("soft").astype(str).str.lower()
    rules["penalty"] = pd.to_numeric(rules["penalty"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return rules.drop_duplicates(subset=["stock_id"], keep="last")


def apply_blacklist(scored_df: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    out = scored_df.copy()
    out["blacklist_penalty"] = 0.0
    out["blacklist_reason"] = ""
    if rules.empty:
        return out

    merged = out.merge(rules, left_on=STOCK_COL, right_on="stock_id", how="left", suffixes=("", "_rule"))
    mode = merged["mode"].fillna("").astype(str).str.lower()
    hard_mask = mode.isin({"hard", "exclude", "hard_exclude"})
    soft_mask = mode.isin({"soft", "penalty", "soft_penalty"})
    merged.loc[soft_mask, "score"] = merged.loc[soft_mask, "score"] - merged.loc[soft_mask, "penalty"].astype(float)
    merged.loc[soft_mask, "blacklist_penalty"] = merged.loc[soft_mask, "penalty"].astype(float)
    merged.loc[soft_mask | hard_mask, "blacklist_reason"] = merged.loc[soft_mask | hard_mask, "reason"].fillna("")
    merged = merged.loc[~hard_mask].copy()
    drop_cols = [c for c in ["stock_id", "mode", "penalty", "reason"] if c in merged.columns]
    return merged.drop(columns=drop_cols)


def apply_candidate_pool(scored_df: pd.DataFrame, candidate_size: int) -> pd.DataFrame:
    if candidate_size <= 0 or STAGE1_SCORE_COL not in scored_df.columns:
        return scored_df
    out = scored_df.copy()
    fallback = out["score"] if "score" in out.columns else pd.Series(0.0, index=out.index)
    stage1_rank_col = STAGE1_RAW_SCORE_COL if STAGE1_RAW_SCORE_COL in out.columns else STAGE1_SCORE_COL
    stage1_for_rank = pd.to_numeric(out[stage1_rank_col], errors="coerce")
    per_date_min = stage1_for_rank.groupby(out[DATE_COL], sort=False).transform("min")
    # Missing Transformer scores should not drift into the top candidate pool as
    # neutral 0.5 scores. Put them below scored names for that date; if a date
    # has no stage1 scores at all, fall back to the current blend score.
    out["_stage1_for_rank"] = stage1_for_rank.fillna(per_date_min - 1.0).fillna(fallback)
    out["_candidate_rank"] = out.groupby(DATE_COL)["_stage1_for_rank"].rank(method="first", ascending=False)
    out = out.loc[out["_candidate_rank"] <= candidate_size].copy()
    return out.drop(columns=["_stage1_for_rank", "_candidate_rank"])


def _has_transformer_artifacts(model_dir: Path) -> bool:
    return (model_dir / "best_model.pth").exists()


def _append_transformer_dir(discovered: List[Path], path: Path) -> None:
    if _has_transformer_artifacts(path) and path not in discovered:
        discovered.append(path)


def _load_stage1_ensemble_manifest() -> Dict[str, object]:
    manifest_path = project_config.get(
        "ensemble_manifest_path",
        str(Path(project_config.get("output_root", "./model")) / "ensemble_summary.json"),
    )
    path = Path(str(manifest_path))
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def discover_transformer_model_dirs(model_root: str | Path, model_dirs_arg: str | None) -> List[Path]:
    if model_dirs_arg:
        dirs = [Path(part.strip()) for part in model_dirs_arg.split(",") if part.strip()]
        return [path for path in dirs if _has_transformer_artifacts(path)]

    root = Path(model_root)
    discovered: List[Path] = []

    manifest = _load_stage1_ensemble_manifest()
    for member in manifest.get("members", []) if isinstance(manifest, dict) else []:
        if not isinstance(member, dict):
            continue
        model_dir = member.get("model_dir") or member.get("output_dir")
        if model_dir:
            _append_transformer_dir(discovered, Path(str(model_dir)))

    for sequence_length in project_config.get("ensemble_sequence_lengths", []):
        for seed in project_config.get("ensemble_seeds", []):
            _append_transformer_dir(
                discovered,
                root / f"{sequence_length}_{project_config['feature_num']}_seed{seed}",
            )

    preferred = [root / f"{project_config['sequence_length']}_{project_config['feature_num']}", root / "60_158+39", root]
    for path in preferred:
        _append_transformer_dir(discovered, path)

    if discovered:
        return discovered
    if root.exists():
        for child in sorted(root.iterdir()):
            if child.is_dir():
                _append_transformer_dir(discovered, child)
    return discovered


def collect_stage1_dates(full_df: pd.DataFrame, args: argparse.Namespace) -> List[pd.Timestamp]:
    if getattr(args, "stage1_date_scope", "all") == "all":
        return sorted(pd.Timestamp(d).normalize() for d in full_df[DATE_COL].dropna().unique())

    # The second-stage ranker trains on historical rows, so scoring only the
    # validation windows leaves most training rows without Transformer features.
    # Keep the narrower mode for compatibility, but include every labeled date
    # that can enter a second-stage train or validation fold plus the latest day.
    dates = {pd.Timestamp(full_df[DATE_COL].max()).normalize()}
    labeled = full_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL]).copy()
    dates.update(pd.Timestamp(d).normalize() for d in labeled[DATE_COL].dropna().unique())
    folds = build_walk_forward_folds(
        labeled[DATE_COL].unique(),
        n_folds=args.n_folds,
        val_window=args.val_window,
        min_train_days=args.min_train_days,
        embargo_days=args.embargo_days,
        fold_step=args.fold_step,
    )
    for _, val_dates in folds:
        dates.update(pd.Timestamp(d).normalize() for d in val_dates)
    return sorted(dates)


def report_stage1_transformer_coverage(out: pd.DataFrame, args: argparse.Namespace) -> None:
    scores = pd.to_numeric(out[STAGE1_SCORE_COL], errors="coerce")

    def coverage(mask: pd.Series) -> Tuple[int, int, float]:
        total = int(mask.sum())
        if total == 0:
            return 0, 0, 0.0
        present = int(scores.loc[mask].notna().sum())
        return present, total, present / total

    all_mask = pd.Series(True, index=out.index)
    labeled_mask = out[TARGET_COL].notna() & out[RANK_TARGET_COL].notna()
    latest_date = out[DATE_COL].max()
    latest_mask = out[DATE_COL].eq(latest_date)

    all_present, all_total, all_ratio = coverage(all_mask)
    labeled_present, labeled_total, labeled_ratio = coverage(labeled_mask)
    latest_present, latest_total, latest_ratio = coverage(latest_mask)
    scored_dates = int(out.loc[scores.notna(), DATE_COL].nunique())
    total_dates = int(out[DATE_COL].nunique())
    print(
        "Stage1 Transformer coverage: "
        f"overall {all_present}/{all_total} ({all_ratio:.2%}), "
        f"labeled {labeled_present}/{labeled_total} ({labeled_ratio:.2%}), "
        f"latest {latest_present}/{latest_total} ({latest_ratio:.2%}), "
        f"dates {scored_dates}/{total_dates}."
    )

    min_coverage = float(getattr(args, "min_transformer_coverage", 0.0))
    if args.stage1_source == "transformer" and labeled_total > 0 and labeled_ratio < min_coverage:
        raise RuntimeError(
            "Transformer Stage1 coverage is too low for second-stage training: "
            f"{labeled_ratio:.2%} < {min_coverage:.2%}. "
            "Set improved_pipeline.stage1_date_scope='all', provide OOF/full-history "
            "stage1 scores, or intentionally change improved_pipeline.stage1_source."
        )


def add_tabular_stage1_scores(full_df: pd.DataFrame) -> pd.DataFrame:
    out = full_df.copy()
    score = np.zeros(len(out), dtype=np.float64)
    weights = {
        "cs_rank_relative_strength_20": 0.25,
        "cs_rank_cs_excess_mean_ret_5": 0.10,
        "cs_rank_cs_excess_median_ret_20": 0.15,
        "cs_rank_open_ret_5": -0.10,
        "cs_rank_close_ret_5": 0.15,
        "cs_rank_close_ret_20": 0.20,
        "cs_rank_volume_ratio_20": 0.10,
        "cs_rank_volatility_20": -0.10,
    }
    used = 0.0
    for col, weight in weights.items():
        if col not in out.columns:
            continue
        score += weight * out[col].fillna(0.5).to_numpy(dtype=np.float64)
        used += abs(weight)
    out[STAGE1_SCORE_COL] = score / used if used > EPS else 0.0
    out["stage1_transformer_available"] = 0.0
    return out


def _stage1_cutoffs(candidate_size: int) -> List[int]:
    cutoffs = {5, 10, 20, 30, 50, 100}
    if candidate_size > 0:
        cutoffs.add(int(candidate_size))
    return sorted(k for k in cutoffs if k > 0)


def _topk_cutoff(s: pd.Series, k: int) -> float:
    values = s.dropna().to_numpy(dtype=np.float64)
    if len(values) == 0:
        return np.nan
    k = min(k, len(values))
    return float(np.partition(values, len(values) - k)[len(values) - k])


def add_stage1_derived_features(full_df: pd.DataFrame, candidate_size: int) -> pd.DataFrame:
    out = full_df.copy()
    if STAGE1_SCORE_COL not in out.columns:
        out[STAGE1_SCORE_COL] = np.nan

    raw_score = pd.to_numeric(out[STAGE1_SCORE_COL], errors="coerce")
    out["stage1_score_model_raw"] = raw_score
    out["stage1_score_before_regime_adjust"] = raw_score
    crowding_penalty_strength = float(project_config.get("stage1_crowding_penalty_strength", 0.0))
    if crowding_penalty_strength > 0:
        if "crowded_leader_score" in out.columns:
            crowded = pd.to_numeric(out["crowded_leader_score"], errors="coerce").fillna(0.5)
        else:
            crowded = pd.Series(0.5, index=out.index)
        stress_candidates = []
        for col in ["market_up_leader_down_stress", "leader_reversal_stress_1", "leader_reversal_stress_5"]:
            if col in out.columns:
                stress_candidates.append(pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0))
        if stress_candidates:
            stress = pd.concat(stress_candidates, axis=1).max(axis=1)
            crowded_excess = ((crowded - 0.50) / 0.50).clip(lower=0.0, upper=1.0)
            penalty = crowding_penalty_strength * stress * crowded_excess
            out["stage1_crowding_penalty"] = penalty
            raw_score = (raw_score - penalty).clip(lower=0.0, upper=1.0)
        else:
            out["stage1_crowding_penalty"] = 0.0
    else:
        out["stage1_crowding_penalty"] = 0.0

    risk_strength = float(project_config.get("stage1_external_risk_penalty_strength", 0.0))
    boost_strength = float(project_config.get("stage1_sector_event_boost_strength", 0.0))
    tech_exposure = pd.Series(0.0, index=out.index)
    if "stage1_sector_technology" in out.columns:
        tech_exposure = pd.to_numeric(out["stage1_sector_technology"], errors="coerce").fillna(0.0)
    if "crowded_leader_score" in out.columns:
        crowded_proxy = ((pd.to_numeric(out["crowded_leader_score"], errors="coerce").fillna(0.5) - 0.5) / 0.5).clip(0.0, 1.0)
        tech_exposure = pd.concat([tech_exposure, crowded_proxy], axis=1).max(axis=1)

    external_risk = pd.Series(0.0, index=out.index)
    for col, weight in [
        ("stage1_event_global_risk", 0.50),
        ("stage1_event_us_tech_risk", 1.00),
        ("stage1_event_tech_penalty", 1.00),
    ]:
        if col in out.columns:
            external_risk = external_risk + weight * pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    external_risk = external_risk.clip(lower=0.0, upper=1.0)
    out["stage1_external_event_penalty"] = risk_strength * external_risk * tech_exposure

    if "stage1_sector_healthcare" in out.columns and "stage1_event_healthcare_boost" in out.columns:
        healthcare = pd.to_numeric(out["stage1_sector_healthcare"], errors="coerce").fillna(0.0)
        healthcare_event = pd.to_numeric(out["stage1_event_healthcare_boost"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        out["stage1_sector_event_boost"] = boost_strength * healthcare_event * healthcare
    else:
        out["stage1_sector_event_boost"] = 0.0

    raw_score = (raw_score - out["stage1_external_event_penalty"] + out["stage1_sector_event_boost"]).clip(lower=0.0, upper=1.0)
    out[STAGE1_RAW_SCORE_COL] = raw_score
    if "stage1_transformer_available" not in out.columns:
        out["stage1_transformer_available"] = raw_score.notna().astype(float)
    out["stage1_score_available"] = raw_score.notna().astype(float)
    out["stage1_score_missing"] = raw_score.isna().astype(float)
    out[STAGE1_SCORE_COL] = raw_score.fillna(0.5)
    if "factor_attention_score" in out.columns:
        factor_score = pd.to_numeric(out["factor_attention_score"], errors="coerce").fillna(0.5)
        out["factor_attention_stage1_agreement"] = 1.0 - (factor_score - out[STAGE1_SCORE_COL]).abs().clip(0.0, 1.0)
        out["factor_attention_stage1_blend"] = 0.60 * factor_score + 0.40 * out[STAGE1_SCORE_COL]

    grouped_score = out.groupby(DATE_COL, sort=False)[STAGE1_RAW_SCORE_COL]
    out["stage1_rank_desc"] = grouped_score.rank(method="first", ascending=False)
    out["stage1_rank"] = out["stage1_rank_desc"]
    out["stage1_rank_pct"] = grouped_score.rank(method="average", pct=True)
    out["stage1_score_z"] = grouped_score.transform(_safe_zscore)
    out["stage1_score_z_by_date"] = out["stage1_score_z"]

    # Fill NaN in stage1-derived features with neutral defaults.
    # stage1_rank_pct / stage1_rank_desc become NaN when raw_score is NaN
    # (stocks not scored by the Transformer). Neutral fill prevents downstream
    # XGBoost NaN-cascades that cause pred_rank to be 87.9% null.
    out["stage1_rank_desc"] = out["stage1_rank_desc"].fillna(out["stage1_rank_desc"].max() + 1 if out["stage1_rank_desc"].notna().any() else 9999)
    out["stage1_rank"] = out["stage1_rank"].fillna(out["stage1_rank"].max() + 1 if out["stage1_rank"].notna().any() else 9999)
    out["stage1_rank_pct"] = out["stage1_rank_pct"].fillna(0.5)
    out["stage1_score_z"] = out["stage1_score_z"].fillna(0.0)
    out["stage1_score_z_by_date"] = out["stage1_score_z_by_date"].fillna(0.0)

    for cutoff in _stage1_cutoffs(candidate_size):
        rank_col = f"stage1_top{cutoff}_flag"
        margin_col = f"stage1_margin_top{cutoff}"
        margin_alias_col = f"stage1_margin_to_top{cutoff}"
        cutoff_score = grouped_score.transform(lambda s, k=cutoff: _topk_cutoff(s, k))
        out[rank_col] = (out["stage1_rank_desc"] <= cutoff).fillna(False).astype(float)
        margin = out[STAGE1_RAW_SCORE_COL] - cutoff_score
        out[margin_col] = margin.fillna(0.0)
        out[margin_alias_col] = margin.fillna(0.0)

    return out


def _first_existing_column(df: pd.DataFrame, candidates: Sequence[str | None]) -> str | None:
    for col in candidates:
        if col and col in df.columns:
            return col
    return None


def load_stage1_score_file(path: str | Path) -> pd.DataFrame:
    score_path = Path(path)
    if not score_path.exists():
        raise FileNotFoundError(f"stage1 score file not found: {score_path}")

    df = pd.read_csv(score_path, dtype={STOCK_COL: str, "stock_id": str, "code": str, "ts_code": str})
    date_col = _first_existing_column(df, [DATE_COL, "date", "datetime", "trade_date"])
    stock_col = _first_existing_column(df, [STOCK_COL, "stock_id", "code", "ts_code"])
    score_col = _first_existing_column(df, [STAGE1_SCORE_COL, "score", "stage1_pred", "prediction"])
    missing = [
        name
        for name, col in [("date", date_col), ("stock", stock_col), ("score", score_col)]
        if col is None
    ]
    if missing:
        raise ValueError(f"stage1 score file missing required column(s): {missing}; path={score_path}")

    out = pd.DataFrame(
        {
            DATE_COL: pd.to_datetime(df[date_col], errors="coerce").dt.normalize(),
            STOCK_COL: normalize_stock_code(df[stock_col]),
            STAGE1_SCORE_COL: pd.to_numeric(df[score_col], errors="coerce"),
        }
    )
    return out.dropna(subset=[DATE_COL, STOCK_COL, STAGE1_SCORE_COL]).drop_duplicates(
        subset=[DATE_COL, STOCK_COL],
        keep="last",
    )


def normalize_transformer_features_for_inference(
    processed: pd.DataFrame,
    features: Sequence[str],
    model_dir: Path,
) -> pd.DataFrame:
    feature_list = list(features)
    out = processed.copy()
    out.loc[:, feature_list] = out.loc[:, feature_list].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    scaler_path = model_dir / "scaler.pkl"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        if getattr(scaler, "method", None) == "daily_cross_sectional_zscore":
            date_col = _first_existing_column(
                out,
                [getattr(scaler, "date_col", None), DATE_COL, "\u65e5\u671f", "\u93c3\u30e6\u6e61", "datetime", "date", "trade_date"],
            )
            if date_col is not None:
                scaler.date_col = date_col
        return transform_with_saved_scaler(scaler, out, feature_list)

    print(f"Stage1 Transformer scaler not found in {model_dir}; using daily cross-sectional z-score.")
    date_col = _first_existing_column(out, [DATE_COL, "\u65e5\u671f", "\u93c3\u30e6\u6e61", "datetime", "date", "trade_date"])
    if date_col is None:
        raise KeyError(f"Transformer processed data missing date column for z-score; columns={list(out.columns[:20])}")
    out.loc[:, feature_list] = out.groupby(date_col, sort=False)[feature_list].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8)
    )
    out.loc[:, feature_list] = out.loc[:, feature_list].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def build_transformer_sequence_cache(
    processed: pd.DataFrame,
    features: Sequence[str],
    stockid2idx: Dict[str, int],
) -> Dict[str, Tuple[np.ndarray, np.ndarray, int]]:
    feature_list = list(features)
    stock_col = _first_existing_column(processed, [STOCK_COL, "\u80a1\u7968\u4ee3\u7801", "\u9472\uff04\u30a8\u6d60\uff47\u721c", "stock_id", "ts_code", "code"])
    date_col = _first_existing_column(processed, [DATE_COL, "\u65e5\u671f", "\u93c3\u30e6\u6e61", "datetime", "date", "trade_date"])
    if stock_col is None or date_col is None:
        raise KeyError(
            f"Transformer processed data missing stock/date columns; "
            f"stock_col={stock_col}, date_col={date_col}, columns={list(processed.columns[:20])}"
        )

    work = processed[[stock_col, date_col] + feature_list].copy()
    work["_stock_key"] = normalize_stock_code(work[stock_col])
    work["_date_key"] = pd.to_datetime(work[date_col], errors="coerce").dt.normalize()
    work = work.dropna(subset=["_date_key", "_stock_key"]).sort_values(["_stock_key", "_date_key"])

    cache: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
    for stock_id, group in work.groupby("_stock_key", sort=False):
        if stock_id not in stockid2idx:
            continue
        dates = group["_date_key"].to_numpy(dtype="datetime64[ns]")
        values = group[feature_list].to_numpy(dtype=np.float32, copy=True)
        cache[stock_id] = (dates, values, stockid2idx[stock_id])
    return cache


def build_cached_inference_sequences(
    sequence_cache: Dict[str, Tuple[np.ndarray, np.ndarray, int]],
    sequence_length: int,
    latest_date: pd.Timestamp,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    date_value = np.datetime64(pd.Timestamp(latest_date).normalize(), "ns")
    sequences: List[np.ndarray] = []
    sequence_stock_ids: List[str] = []
    stock_indices: List[int] = []

    for stock_id, (dates, values, stock_idx) in sequence_cache.items():
        end = int(np.searchsorted(dates, date_value, side="right"))
        if end < sequence_length:
            continue
        sequences.append(values[end - sequence_length : end])
        sequence_stock_ids.append(stock_id)
        stock_indices.append(stock_idx)

    if not sequences:
        raise ValueError("no available Transformer inference sequences")

    return (
        np.asarray(sequences, dtype=np.float32),
        sequence_stock_ids,
        np.asarray(stock_indices, dtype=np.int64),
    )


def compute_transformer_stage1_scores(
    raw_df: pd.DataFrame,
    dates: Sequence[pd.Timestamp],
    model_dirs: Sequence[Path],
    data_path: str,
    device_name: str,
) -> pd.DataFrame:
    if not dates or not model_dirs:
        return pd.DataFrame(columns=[DATE_COL, STOCK_COL, STAGE1_SCORE_COL])

    import torch
    import predict as transformer_predict
    # Try to load StockTransformer matching checkpoint architecture.
    # code2/src/model.py = older checkpoints; code/src/model.py = newer.
    # Detect by checking state_dict keys.
    _stock_transformer = None
    _code2_model_path = Path(__file__).resolve().parent.parent.parent / "code2" / "src" / "model.py"
    try:
        if _code2_model_path.exists():
            import importlib.util
            _spec = importlib.util.spec_from_file_location("_st_code2", str(_code2_model_path))
            _mod = importlib.util.module_from_spec(_spec)
            sys.modules.setdefault("_st_code2", _mod)
            _spec.loader.exec_module(_mod)
            _stock_transformer = _mod.StockTransformer
    except Exception:
        pass
    if _stock_transformer is None:
        from model import StockTransformer as _stock_transformer

    # Determine which StockTransformer class matches the checkpoint
    from model import StockTransformer as _st_new
    checkpoint = torch.load(str(model_dirs[0] / "best_model.pth"), map_location="cpu", weights_only=False)
    has_new_keys = any(k.startswith("kline_attention") or k.startswith("attention_fusion")
                       or "temporal_bias" in k for k in checkpoint.keys())
    if has_new_keys:
        StockTransformer = _st_new
    else:
        StockTransformer = _stock_transformer if _stock_transformer is not _st_new else _st_new
        if _stock_transformer is _st_new:
            # Both are the same (no code2 fallback), use new
            StockTransformer = _st_new
    from device_utils import amp_enabled, autocast_context

    stock_ids = sorted(normalize_stock_code(raw_df[STOCK_COL]).unique())
    stockid2idx = {sid: idx for idx, sid in enumerate(stock_ids)}
    first_model_config = transformer_predict.load_model_config(str(model_dirs[0]))
    transformer_predict.config["data_path"] = data_path
    transformer_predict.config["feature_num"] = first_model_config.get(
        "feature_num",
        transformer_predict.config.get("feature_num"),
    )
    processed_base, features = transformer_predict.preprocess_predict_data(raw_df, stockid2idx)
    processed_base[features] = processed_base[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if device_name == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    print(f"Stage1 Transformer device: {device}")

    date_list = [pd.Timestamp(date).normalize() for date in dates]
    member_weights = transformer_predict.ensemble_member_weights(list(model_dirs))
    print(f"Stage1 Transformer ensemble method: {transformer_predict.config.get('ensemble_score_method')}")
    print(f"Stage1 Transformer member weights: {member_weights}")
    score_accumulator: Dict[Tuple[pd.Timestamp, str], List[Tuple[float, float]]] = {}
    for model_dir in model_dirs:
        model_config = transformer_predict.load_model_config(str(model_dir))
        model_config["require_cuda"] = False
        if device.type == "cpu":
            model_config["device"] = "cpu"
        member_weight = float(member_weights.get(model_dir, 1.0))

        processed = normalize_transformer_features_for_inference(processed_base, features, model_dir)
        sequence_cache = build_transformer_sequence_cache(processed, features, stockid2idx)
        model = StockTransformer(input_dim=len(features), config=model_config, num_stocks=len(stock_ids))
        model.load_state_dict(torch.load(model_dir / "best_model.pth", map_location=device))
        model.to(device)
        model.eval()
        use_amp = amp_enabled(model_config, device)

        with torch.no_grad():
            for date in date_list:
                try:
                    seq_np, seq_stock_ids, stock_idx_np = build_cached_inference_sequences(
                        sequence_cache,
                        int(model_config["sequence_length"]),
                        date,
                    )
                except ValueError:
                    continue
                x = torch.from_numpy(seq_np).unsqueeze(0).to(device)
                stock_indices = torch.from_numpy(stock_idx_np).unsqueeze(0).to(device)
                with autocast_context(device, use_amp):
                    outputs = model(x, stock_indices, return_dict=True)
                    raw_scores = transformer_predict.blend_model_outputs(outputs, model_config)
                ranked_scores = transformer_predict.rank_percentiles(raw_scores)
                for stock_id, score in zip(seq_stock_ids, ranked_scores):
                    key = (date, str(stock_id).zfill(6))
                    score_accumulator.setdefault(key, []).append((float(score), member_weight))

    rows = []
    max_members = len(model_dirs)
    for (date, stock_id), score_weight_pairs in score_accumulator.items():
        scores = np.asarray([pair[0] for pair in score_weight_pairs], dtype=np.float64)
        weights = np.asarray([pair[1] for pair in score_weight_pairs], dtype=np.float64)
        weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0).clip(min=0.0)
        if weights.sum() <= 0:
            weights = np.ones_like(scores)
        weights = weights / weights.sum()
        mean_score = float(np.sum(scores * weights))
        variance = float(np.sum(weights * (scores - mean_score) ** 2)) if len(scores) else 0.0
        rows.append(
            {
                DATE_COL: date,
                STOCK_COL: stock_id,
                STAGE1_SCORE_COL: transformer_predict.combine_ensemble_member_scores(score_weight_pairs, max_members),
                "stage1_ensemble_mean": mean_score,
                "stage1_ensemble_std": variance ** 0.5,
                "stage1_ensemble_members": len(score_weight_pairs),
                "stage1_ensemble_coverage": len(score_weight_pairs) / max(1, max_members),
            }
        )
    return pd.DataFrame(rows)


def add_stage1_scores(raw_df: pd.DataFrame, full_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if getattr(args, "stage1_score_path", None):
        stage1_scores = load_stage1_score_file(args.stage1_score_path)
        print(f"Loaded Stage1 score file: {args.stage1_score_path} ({len(stage1_scores)} rows).")
        out = full_df.merge(stage1_scores, on=[DATE_COL, STOCK_COL], how="left")
        out["stage1_transformer_score_raw"] = pd.to_numeric(out[STAGE1_SCORE_COL], errors="coerce")
        out["stage1_transformer_available"] = out["stage1_transformer_score_raw"].notna().astype(float)
        report_stage1_transformer_coverage(out, args)
        missing = int(out[STAGE1_SCORE_COL].isna().sum())
        if missing:
            if args.stage1_source == "auto":
                print(f"Stage1 score file missing {missing} row(s); falling back per-row where needed.")
                fallback = add_tabular_stage1_scores(full_df)[[DATE_COL, STOCK_COL, STAGE1_SCORE_COL]]
                out = out.merge(fallback, on=[DATE_COL, STOCK_COL], how="left", suffixes=("", "_fallback"))
                out[STAGE1_SCORE_COL] = out[STAGE1_SCORE_COL].fillna(out[f"{STAGE1_SCORE_COL}_fallback"])
                out = out.drop(columns=[f"{STAGE1_SCORE_COL}_fallback"])
            else:
                print(f"Stage1 score file missing {missing} row(s); using neutral missing-stage1 features.")
        return add_stage1_derived_features(out, args.candidate_size)

    if args.stage1_source == "none":
        out = full_df.copy()
        out[STAGE1_SCORE_COL] = np.nan
        return out

    if args.stage1_source in {"transformer", "auto"}:
        model_dirs = discover_transformer_model_dirs(args.transformer_model_root, args.transformer_model_dirs)
        if model_dirs:
            try:
                dates = collect_stage1_dates(full_df, args)
                print(
                    f"Stage1 Transformer candidate recall: {len(model_dirs)} model(s), "
                    f"{len(dates)} date(s), top{args.candidate_size} pool."
                )
                print(
                    "Stage1 warning: scoring history with the current Transformer checkpoint is not "
                    "OOF. For leak-free second-stage validation, pass OOF scores via --stage1-score-path."
                )
                stage1_scores = compute_transformer_stage1_scores(
                    raw_df=raw_df,
                    dates=dates,
                    model_dirs=model_dirs,
                    data_path=args.data_path,
                    device_name=args.transformer_device,
                )
                if not stage1_scores.empty:
                    out = full_df.merge(stage1_scores, on=[DATE_COL, STOCK_COL], how="left")
                    out["stage1_transformer_score_raw"] = pd.to_numeric(out[STAGE1_SCORE_COL], errors="coerce")
                    out["stage1_transformer_available"] = out["stage1_transformer_score_raw"].notna().astype(float)
                    report_stage1_transformer_coverage(out, args)
                    missing = int(out[STAGE1_SCORE_COL].isna().sum())
                    if missing:
                        if args.stage1_source == "auto":
                            print(f"Stage1 Transformer scores missing for {missing} row(s); falling back per-row where needed.")
                            fallback = add_tabular_stage1_scores(full_df)[[DATE_COL, STOCK_COL, STAGE1_SCORE_COL]]
                            out = out.merge(fallback, on=[DATE_COL, STOCK_COL], how="left", suffixes=("", "_fallback"))
                            out[STAGE1_SCORE_COL] = out[STAGE1_SCORE_COL].fillna(out[f"{STAGE1_SCORE_COL}_fallback"])
                            out = out.drop(columns=[f"{STAGE1_SCORE_COL}_fallback"])
                        else:
                            print(f"Stage1 Transformer scores missing for {missing} row(s); using neutral missing-stage1 features.")
                    return add_stage1_derived_features(out, args.candidate_size)
                if args.stage1_source == "transformer":
                    raise RuntimeError("Stage1 Transformer produced no scores.")
                print("Stage1 Transformer produced no scores; falling back to tabular stage1 scores.")
            except Exception as exc:
                if args.stage1_source == "transformer":
                    raise RuntimeError(f"Stage1 Transformer scoring failed: {exc}") from exc
                print(f"Stage1 Transformer scoring failed ({exc}); falling back to tabular stage1 scores.")
        else:
            if args.stage1_source == "transformer":
                raise FileNotFoundError(
                    f"No Transformer artifacts found for stage1 under {args.transformer_model_root}."
                )
            print("No Transformer artifacts found for stage1; falling back to tabular stage1 scores.")

    return add_stage1_derived_features(add_tabular_stage1_scores(full_df), args.candidate_size)


def resolve_portfolio_softmax_temperature(scores: np.ndarray) -> float:
    configured = PORTFOLIO_SOFTMAX_TEMPERATURE
    if configured is None or str(configured).lower() in {"auto", "adaptive", "std"}:
        score_std = float(np.nanstd(scores))
        if not np.isfinite(score_std):
            score_std = 0.0
        return max(score_std, PORTFOLIO_SOFTMAX_MIN_TEMPERATURE)

    temperature = float(configured)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "improved_pipeline.portfolio_softmax_temperature must be positive or 'auto'"
        )
    return max(temperature, 1e-6)


def _cap_and_normalize_weights(weights: np.ndarray, max_weight: float) -> np.ndarray:
    weights = np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.clip(weights, 0.0, None)
    n = len(weights)
    if n == 0:
        return weights
    max_weight = max(float(max_weight), 1.0 / n)
    if weights.sum() <= EPS:
        weights = np.ones(n, dtype=np.float64)
    weights /= weights.sum()
    fixed = np.zeros(n, dtype=bool)
    result = np.zeros(n, dtype=np.float64)
    while True:
        free = ~fixed
        remaining = 1.0 - result[fixed].sum()
        if not free.any():
            break
        free_base = weights[free]
        if free_base.sum() <= EPS:
            proposed = np.full(free.sum(), remaining / free.sum())
        else:
            proposed = free_base / free_base.sum() * remaining
        over = proposed > max_weight + EPS
        if not over.any():
            result[free] = proposed
            break
        free_idx = np.flatnonzero(free)
        capped_idx = free_idx[over]
        result[capped_idx] = max_weight
        fixed[capped_idx] = True
    return result / (result.sum() + EPS)


def _portfolio_weights(selected: pd.DataFrame, method: str) -> np.ndarray:
    n = len(selected)
    if n == 0:
        return np.array([], dtype=float)

    if method == "equal_top5":
        return np.full(n, 1.0 / n)
    if method == "rank_decay_top5":
        return _cap_and_normalize_weights(np.power(0.78, np.arange(n, dtype=float)), PORTFOLIO_MAX_WEIGHT)
    if method == "rank_score_weighted_top5":
        # Use exponential decay based on rank position: weight ∝ exp(-rank / tau)
        # tau=2.0 gives roughly [0.30, 0.27, 0.18, 0.12, 0.08] for 5 stocks (capped at 0.30).
        # More differentiated than equal_top5, more stable than softmax on flat scores.
        tau = 2.0
        ranks = np.arange(1, n + 1, dtype=float)
        weights = np.exp(-ranks / tau)
        return _cap_and_normalize_weights(weights, PORTFOLIO_MAX_WEIGHT)
    if method == "equal_top4_cash":
        return np.full(n, 0.2)
    if method == "equal_top3_cash":
        return np.full(n, 0.2)
    if method == "equal_top2_cash":
        return np.full(n, 0.2)
    if method == "equal_top1_cash":
        return np.full(n, 0.2)

    scores = selected["score"].to_numpy(dtype=float)
    if method == "softmax_top5":
        temp = resolve_portfolio_softmax_temperature(scores)
        shifted = (scores - np.nanmax(scores)) / temp
        weights = np.exp(np.clip(shifted, -20, 20))
        return weights / (weights.sum() + EPS)

    if method == "capped_softmax_top5":
        temp = resolve_portfolio_softmax_temperature(scores)
        shifted = (scores - np.nanmax(scores)) / temp
        weights = np.exp(np.clip(shifted, -20, 20))
        return _cap_and_normalize_weights(weights, PORTFOLIO_MAX_WEIGHT)

    if method == "linear_positive_top5":
        shifted = scores - np.nanmin(scores)
        weights = np.clip(shifted, 0, None) + 1e-4
        return weights / (weights.sum() + EPS)

    if method == "risk_adjusted_top5":
        vol = selected.get("volatility_20", pd.Series(0.02, index=selected.index)).fillna(0.02).to_numpy(dtype=float)
        shifted = scores - np.nanmin(scores)
        weights = (np.clip(shifted, 0, None) + 1e-4) / (np.clip(vol, 0.005, None))
        return weights / (weights.sum() + EPS)

    if method == "confidence_gate_top5":
        pred_pos = selected.get("pred_pos", pd.Series(0.5, index=selected.index)).fillna(0.5).to_numpy(dtype=float)
        pred_gate = selected.get("pred_gate", pd.Series(0.5, index=selected.index)).fillna(0.5).to_numpy(dtype=float)
        confidence = float(np.nanmean(0.6 * pred_pos + 0.4 * pred_gate))
        exposure = float(np.clip((confidence - 0.45) / 0.25, 0.35, 1.0))
        return np.full(n, exposure / n)

    if method == "confidence_risk_adjusted_top5":
        vol = selected.get("volatility_20", pd.Series(0.02, index=selected.index)).fillna(0.02).to_numpy(dtype=float)
        pred_pos = selected.get("pred_pos", pd.Series(0.5, index=selected.index)).fillna(0.5).to_numpy(dtype=float)
        pred_gate = selected.get("pred_gate", pd.Series(0.5, index=selected.index)).fillna(0.5).to_numpy(dtype=float)
        confidence = np.clip(0.6 * pred_pos + 0.4 * pred_gate, 0.0, 1.0)
        shifted = scores - np.nanmin(scores)
        weights = (np.clip(shifted, 0, None) + 1e-4) * confidence / np.clip(vol, 0.005, None)
        weights = weights / (weights.sum() + EPS)
        exposure = float(np.clip((float(np.nanmean(confidence)) - 0.45) / 0.25, 0.35, 1.0))
        return weights * exposure

    raise ValueError(f"unknown portfolio method: {method}")


def build_portfolio(day_df: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "equal_top4_cash":
        k = 4
    elif method == "equal_top3_cash":
        k = 3
    elif method == "equal_top2_cash":
        k = 2
    elif method == "equal_top1_cash":
        k = 1
    else:
        k = 5
    selected = day_df.sort_values("score", ascending=False).head(k).copy()
    selected["weight"] = _portfolio_weights(selected, method)
    return selected


def max_drawdown(returns: List[float]) -> float:
    if not returns:
        return 0.0
    equity = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    peak = np.maximum.accumulate(equity)
    drawdown = equity / (peak + EPS) - 1.0
    return float(drawdown.min())


def evaluate_portfolio(scored_df: pd.DataFrame, method: str) -> Dict[str, object]:
    daily_returns: List[float] = []
    random_returns: List[float] = []
    oracle_returns: List[float] = []
    final_scores: List[float] = []
    top1_hits: List[float] = []
    top3_hits: List[float] = []
    top5_hits: List[float] = []
    selected_preview: List[str] = []

    for date, group in scored_df.groupby(DATE_COL, sort=True):
        group = group.dropna(subset=[TARGET_COL, "score"]).copy()
        if len(group) < 5:
            continue
        selected = build_portfolio(group, method)
        ret = float((selected[TARGET_COL] * selected["weight"]).sum())
        daily_returns.append(ret)

        true_sorted = group.sort_values(TARGET_COL, ascending=False)
        oracle = float(true_sorted.head(5)[TARGET_COL].mean())
        random_ret = float(group[TARGET_COL].mean())
        oracle_returns.append(oracle)
        random_returns.append(random_ret)
        denom = oracle - random_ret
        final_scores.append((ret - random_ret) / (denom + EPS) if abs(denom) > 1e-9 else 0.0)

        selected_stocks = set(selected[STOCK_COL].astype(str))
        top1 = set(true_sorted.head(1)[STOCK_COL].astype(str))
        top3 = set(true_sorted.head(3)[STOCK_COL].astype(str))
        top5 = set(true_sorted.head(5)[STOCK_COL].astype(str))
        top1_hits.append(float(len(selected_stocks & top1) > 0))
        top3_hits.append(float(len(selected_stocks & top3) / max(1, len(top3))))
        top5_hits.append(float(len(selected_stocks & top5) / max(1, len(top5))))
        if len(selected_preview) < 3:
            ids = ",".join(selected[STOCK_COL].astype(str).tolist())
            selected_preview.append(f"{pd.Timestamp(date).date()}:{ids}")

    return {
        "portfolio_return": float(np.mean(daily_returns)) if daily_returns else 0.0,
        "portfolio_return_std": float(np.std(daily_returns)) if daily_returns else 0.0,
        "portfolio_cumulative_return": float(np.prod(1.0 + np.asarray(daily_returns)) - 1.0) if daily_returns else 0.0,
        "max_drawdown": max_drawdown(daily_returns),
        "random_return": float(np.mean(random_returns)) if random_returns else 0.0,
        "oracle_top5_return": float(np.mean(oracle_returns)) if oracle_returns else 0.0,
        "final_score": float(np.mean(final_scores)) if final_scores else 0.0,
        "top1_hit": float(np.mean(top1_hits)) if top1_hits else 0.0,
        "top3_hit": float(np.mean(top3_hits)) if top3_hits else 0.0,
        "top5_hit": float(np.mean(top5_hits)) if top5_hits else 0.0,
        "selected_preview": " | ".join(selected_preview),
        "days": len(daily_returns),
    }


def run_walk_forward(
    full_df: pd.DataFrame,
    feature_cols: List[str],
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    labeled = full_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL]).copy()
    folds = build_walk_forward_folds(
        labeled[DATE_COL].unique(),
        n_folds=args.n_folds,
        val_window=args.val_window,
        min_train_days=args.min_train_days,
        embargo_days=args.embargo_days,
        fold_step=args.fold_step,
    )
    blacklist_rules = load_blacklist(args.blacklist_path)

    rows: List[Dict[str, object]] = []
    for fold_idx, (train_dates, val_dates) in enumerate(folds, start=1):
        train_mask = labeled[DATE_COL].isin(train_dates)
        val_mask = labeled[DATE_COL].isin(val_dates)
        train_df = labeled.loc[train_mask].copy()
        val_df = labeled.loc[val_mask].copy()
        print(
            f"Fold {fold_idx}: train {train_dates[0].date()}~{train_dates[-1].date()} "
            f"({len(train_df)} rows), embargo={args.embargo_days}d, "
            f"val {val_dates[0].date()}~{val_dates[-1].date()} ({len(val_df)} rows)"
        )
        bundle = fit_model_bundle(train_df, feature_cols, args.backend, args.seed + fold_idx, args.max_iter)
        pred_df = add_model_predictions(bundle, val_df)

        enabled_blends = PIPELINE_CONFIG.get("enabled_blends", list(BLEND_CONFIGS))
        for blend_name in enabled_blends:
            if blend_name not in BLEND_CONFIGS:
                raise ValueError(f"unknown enabled blend: {blend_name}")
            blend = BLEND_CONFIGS[blend_name]
            scored = add_blend_score(pred_df, blend)
            candidate_size = 0 if args.stage1_source == "none" else args.candidate_size
            scored = apply_candidate_pool(scored, candidate_size)
            scored = apply_blacklist(scored, blacklist_rules)
            for method in PORTFOLIO_METHODS:
                metrics = evaluate_portfolio(scored, method)
                experiment_name = f"{blend_name}+{method}"
                rows.append(
                    {
                        "experiment_name": experiment_name,
                        "fold": fold_idx,
                        "backend": bundle.backend,
                        "features_count": len(feature_cols),
                        "model_params": json.dumps(bundle.params, ensure_ascii=False),
                        "validation_start": val_dates[0].strftime("%Y-%m-%d"),
                        "validation_end": val_dates[-1].strftime("%Y-%m-%d"),
                        "portfolio_method": method,
                        "blend": json.dumps(blend, ensure_ascii=False),
                        "candidate_size": candidate_size,
                        "stage1_source": args.stage1_source,
                        "blacklist_rules": int(len(blacklist_rules)),
                        "beats_0.135": metrics["portfolio_return"] > 0.135,
                        **metrics,
                    }
                )

    log_df = pd.DataFrame(rows)
    if log_df.empty:
        raise ValueError("walk-forward validation produced no experiment rows")

    summary = (
        log_df.groupby("experiment_name")
        .agg(
            backend=("backend", "last"),
            features_count=("features_count", "last"),
            stage1_source=("stage1_source", "last"),
            candidate_size=("candidate_size", "last"),
            folds=("fold", "nunique"),
            portfolio_return=("portfolio_return", "mean"),
            portfolio_return_std=("portfolio_return", "std"),
            worst_window_score=("portfolio_return", "min"),
            win_rate=("portfolio_return", lambda x: float((x > 0).mean())),
            portfolio_cumulative_return=("portfolio_cumulative_return", "mean"),
            max_drawdown=("max_drawdown", "mean"),
            worst_max_drawdown=("max_drawdown", "min"),
            final_score=("final_score", "mean"),
            top1_hit=("top1_hit", "mean"),
            top3_hit=("top3_hit", "mean"),
            top5_hit=("top5_hit", "mean"),
            random_return=("random_return", "mean"),
            oracle_top5_return=("oracle_top5_return", "mean"),
        )
        .reset_index()
    )
    summary["portfolio_return_std"] = summary["portfolio_return_std"].fillna(0.0)
    summary["selection_score"] = (
        summary["portfolio_return"]
        - 0.5 * summary["portfolio_return_std"]
        + 0.2 * summary["worst_window_score"]
    )
    summary["robust_score"] = (
        summary["portfolio_return"]
        - 0.7 * summary["portfolio_return_std"]
        + 0.3 * summary["worst_window_score"]
        + 0.005 * summary["win_rate"]
    )
    summary = summary.sort_values(["robust_score", "selection_score", "final_score"], ascending=False).reset_index(drop=True)
    return log_df, summary


def sort_summary_for_selection(
    summary: pd.DataFrame,
    selection_metric: str,
    min_win_rate: float = 0.0,
    min_worst_window: float = -1.0,
) -> pd.DataFrame:
    if selection_metric not in summary.columns:
        raise ValueError(f"selection metric not found in summary: {selection_metric}")
    eligible = summary.copy()
    if "win_rate" in eligible.columns:
        eligible = eligible.loc[eligible["win_rate"] >= min_win_rate].copy()
    if "worst_window_score" in eligible.columns:
        eligible = eligible.loc[eligible["worst_window_score"] >= min_worst_window].copy()
    if eligible.empty:
        relaxed_min_win_rate = max(0.50, min_win_rate - 0.10)
        relaxed_min_worst_window = -0.01 if min_worst_window >= 0.0 else min_worst_window - 0.01
        relaxed = summary.copy()
        if "win_rate" in relaxed.columns:
            relaxed = relaxed.loc[relaxed["win_rate"] >= relaxed_min_win_rate].copy()
        if "worst_window_score" in relaxed.columns:
            relaxed = relaxed.loc[relaxed["worst_window_score"] >= relaxed_min_worst_window].copy()
        if relaxed.empty:
            print(
                "No validation config passed strict or relaxed robustness gates; "
                "falling back to all validation configs."
            )
            eligible = summary.copy()
        else:
            print(
                "No validation config passed the strict robustness gates; "
                f"using relaxed gates win_rate>={relaxed_min_win_rate:.2f}, "
                f"worst_window_score>={relaxed_min_worst_window:.4f}."
            )
            eligible = relaxed
    return eligible.sort_values([selection_metric, "final_score"], ascending=False).reset_index(drop=True)


def choose_final_config(
    summary: pd.DataFrame,
    selection_metric: str,
    min_win_rate: float = 0.0,
    min_worst_window: float = -1.0,
) -> Tuple[str, str, Dict[str, float], pd.DataFrame]:
    ordered = sort_summary_for_selection(
        summary,
        selection_metric,
        min_win_rate=min_win_rate,
        min_worst_window=min_worst_window,
    )
    best_name = str(ordered.iloc[0]["experiment_name"])
    blend_name, method = best_name.split("+", 1)
    return blend_name, method, BLEND_CONFIGS[blend_name], ordered


def format_weights_sum_to_one(weights: Sequence[float]) -> List[str]:
    weights_np = np.asarray(weights, dtype=np.float64)
    weights_np = np.nan_to_num(weights_np, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
    total = float(weights_np.sum())
    if total <= 0:
        raise ValueError("portfolio weights sum to zero before CSV formatting")
    weights_np = weights_np / total

    formatted: List[Decimal] = []
    running = Decimal("0")
    for weight in weights_np[:-1]:
        value = Decimal(str(float(weight))).quantize(WEIGHT_QUANT, rounding=ROUND_HALF_UP)
        formatted.append(value)
        running += value
    last = (Decimal("1") - running).quantize(WEIGHT_QUANT, rounding=ROUND_HALF_UP)
    if last < 0:
        raise ValueError(f"rounded portfolio weights exceed 1 before the final row: {formatted}")
    formatted.append(last)
    return [format(value, ".10f") for value in formatted]


def save_result_csv(final_scored: pd.DataFrame, method: str, output_path: Path) -> pd.DataFrame:
    portfolio = build_portfolio(final_scored, method)
    result = pd.DataFrame(
        {
            "stock_id": portfolio[STOCK_COL].astype(str).str.zfill(6),
            "weight": format_weights_sum_to_one(portfolio["weight"]),
        }
    )
    if len(result) > 5:
        raise ValueError("result has more than 5 stocks")
    if result["weight"].map(Decimal).sum() != Decimal("1.0000000000"):
        raise ValueError("result weights do not sum to 1 after formatting")
    if pd.to_numeric(result["weight"]).sum() > 1.0 + 1e-9:
        raise ValueError("result weights sum to more than 1")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def write_prediction_report(
    result_df: pd.DataFrame,
    final_scored: pd.DataFrame,
    latest_date: pd.Timestamp,
    data_path: str | Path,
    report_path: str | Path,
) -> pd.DataFrame:
    selected_cols = [
        STOCK_COL, "score", STAGE1_SCORE_COL, "pred_rank", "pred_pos", "pred_gate",
        "pred_reg", "volatility_20", "close_ret_5", "close_ret_20",
    ]
    selected_cols = [col for col in selected_cols if col in final_scored.columns]
    details = final_scored.sort_values("score", ascending=False).drop_duplicates(STOCK_COL)[selected_cols]
    report = result_df.copy()
    report["stock_id"] = normalize_stock_code(report["stock_id"])
    report["weight"] = pd.to_numeric(report["weight"], errors="coerce")
    report = report.merge(details, left_on="stock_id", right_on=STOCK_COL, how="left").drop(
        columns=[STOCK_COL], errors="ignore"
    )

    stock_list_path = Path(data_path) / "hs300_stock_list.csv"
    if stock_list_path.exists():
        stock_list = pd.read_csv(stock_list_path, dtype=str)
        code_col = _pick_column(stock_list, ["纯代码", "symbol", "con_code", "ts_code", "code", STOCK_COL])
        name_col = _pick_column(stock_list, ["code_name", "name", "股票名称"])
        if code_col is not None and name_col is not None:
            names = pd.DataFrame(
                {
                    "stock_id": normalize_stock_code(stock_list[code_col]),
                    "stock_name": stock_list[name_col].fillna(""),
                }
            ).drop_duplicates("stock_id", keep="last")
            report = report.merge(names, on="stock_id", how="left")

    as_of = pd.Timestamp(latest_date).normalize()
    report.insert(0, "as_of_date", as_of.strftime("%Y-%m-%d"))
    report.insert(1, "forecast_start", (as_of + pd.offsets.BDay(1)).strftime("%Y-%m-%d"))
    report.insert(2, "forecast_end", (as_of + pd.offsets.BDay(5)).strftime("%Y-%m-%d"))
    report.insert(3, "selection_rank", np.arange(1, len(report) + 1))
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(destination, index=False, encoding="utf-8-sig")
    return report


def selected_config_path(model_dir: Path) -> Path:
    return model_dir / "selected_config.json"


def save_selected_config(
    model_dir: Path,
    blend_name: str,
    method: str,
    blend: Dict[str, float],
    args: argparse.Namespace,
) -> None:
    payload = {
        "blend_name": blend_name,
        "portfolio_method": method,
        "blend": blend,
        "selection_metric": args.selection_metric,
        "stage1_source": args.stage1_source,
        "candidate_size": int(args.candidate_size),
        "blacklist_path": args.blacklist_path,
        "gate_rank_pct": float(args.gate_rank_pct),
        "gate_max_drawdown": float(args.gate_max_drawdown),
        "feature_mode": SECOND_STAGE_FEATURE_MODE,
        "portfolio_softmax_temperature": PORTFOLIO_SOFTMAX_TEMPERATURE,
        "portfolio_softmax_min_temperature": PORTFOLIO_SOFTMAX_MIN_TEMPERATURE,
        "per_stock_trees": not bool(args.disable_per_stock_trees),
        "per_stock_min_samples": int(args.per_stock_min_samples),
        "per_stock_max_models": int(args.per_stock_max_models),
        "stage2_model_heads": sorted(STAGE2_MODEL_HEADS),
    }
    selected_config_path(model_dir).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_selected_config(model_dir: Path) -> Dict[str, object]:
    path = selected_config_path(model_dir)
    if not path.exists():
        raise FileNotFoundError(f"selected config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def apply_selected_config_to_args(args: argparse.Namespace, selected: Dict[str, object]) -> None:
    for name in [
        "stage1_source",
        "candidate_size",
        "blacklist_path",
        "gate_rank_pct",
        "gate_max_drawdown",
        "selection_metric",
        "per_stock_min_samples",
        "per_stock_max_models",
    ]:
        if name in selected:
            setattr(args, name, selected[name])
    if "per_stock_trees" in selected:
        args.disable_per_stock_trees = not bool(selected["per_stock_trees"])


def build_feature_frame(raw_df: pd.DataFrame, provider, args: argparse.Namespace) -> Tuple[pd.DataFrame, List[str]]:
    full_df, _ = engineer_features(
        raw_df,
        provider,
        gate_rank_pct=args.gate_rank_pct,
        gate_max_drawdown=args.gate_max_drawdown,
    )
    full_df = add_stage1_scores(raw_df, full_df, args)
    feature_cols = infer_feature_columns(full_df)
    return full_df, feature_cols


def write_latest_result(
    full_df: pd.DataFrame,
    final_bundle: ModelBundle,
    blend: Dict[str, float],
    method: str,
    args: argparse.Namespace,
    logs_dir: Path,
    output_path: Path,
) -> pd.DataFrame:
    latest_date = full_df[DATE_COL].max()
    latest_df = full_df[full_df[DATE_COL] == latest_date].copy()
    final_pred = add_model_predictions(final_bundle, latest_df)
    blacklist_rules = load_blacklist(args.blacklist_path)
    final_scored = add_blend_score(final_pred, blend)
    candidate_size = 0 if args.stage1_source == "none" else int(args.candidate_size)
    final_scored = apply_candidate_pool(final_scored, candidate_size)
    final_scored = apply_blacklist(final_scored, blacklist_rules).sort_values("score", ascending=False)
    final_scored.to_csv(logs_dir / "latest_scores.csv", index=False, encoding="utf-8")
    result = save_result_csv(final_scored, method, output_path)
    report_path = getattr(args, "prediction_report_path", "./output/next_week_prediction.csv")
    write_prediction_report(result, final_scored, latest_date, args.data_path, report_path)
    return result


def write_experiment_docs(
    path: Path,
    log_df: pd.DataFrame,
    summary: pd.DataFrame,
    result_df: pd.DataFrame,
    baseline_score: float | None,
    output_path: Path,
    selection_metric: str,
) -> None:
    best = summary.iloc[0].to_dict()
    top_rows = summary.head(10)
    candidate_size = int(best.get("candidate_size", 0))
    candidate_description = "no hard filter" if candidate_size <= 0 else f"top{candidate_size}"
    lines = [
        "# Improved Experiments",
        "",
        "## Baseline Snapshot",
        "",
        "- Original project: Transformer cross-sectional ranker, 60-day sequence, 158+39 TA/alpha features.",
        "- Label target: T+1 open to T+5 open return.",
        "- New structure: lightweight regime-gated factor attention plus pairwise rank and drawdown-risk heads.",
    ]
    if baseline_score is not None:
        lines.append(f"- Existing output/result.csv self score on local test.csv: {baseline_score:.8f}.")
    lines.extend(
        [
            "",
            "## Selected Walk-Forward Experiment",
            "",
            f"- Selection metric: {selection_metric}",
            f"- Experiment: {best['experiment_name']}",
            f"- Stage1/candidate pool: {best.get('stage1_source', 'unknown')}, {candidate_description}",
            f"- Mean portfolio return: {best['portfolio_return']:.8f}",
            f"- Return std / worst window / win rate: {best['portfolio_return_std']:.8f} / "
            f"{best['worst_window_score']:.8f} / {best['win_rate']:.4f}",
            f"- Mean final_score-style metric: {best['final_score']:.8f}",
            f"- Top1/Top3/Top5 hit: {best['top1_hit']:.4f} / {best['top3_hit']:.4f} / {best['top5_hit']:.4f}",
            f"- Selection score: {best['selection_score']:.8f}",
            "",
            "## Top Experiments By Selection Metric",
            "",
            top_rows[
                [
                    "experiment_name",
                    "portfolio_return",
                    "final_score",
                    "selection_score",
                    "robust_score",
                    "worst_window_score",
                    "win_rate",
                    "top5_hit",
                    "worst_max_drawdown",
                ]
            ].to_markdown(index=False),
            "",
            "## Final Result",
            "",
            f"- Result path: {output_path.as_posix()}",
            "",
            result_df.to_markdown(index=False),
            "",
            "## Tushare Switch",
            "",
            "Set `config['improved_pipeline']['provider'] = 'tushare'` and configure `TUSHARE_TOKEN` in the environment. "
            "Without a token or the tushare package, the provider uses local CSV snapshots.",
            "",
            "## Notes",
            "",
            "- News/sentiment features are optional. If `data/news_features.csv` is absent, zero lagged placeholders are used.",
            "- `data/blacklist.csv` is optional. Soft penalties adjust scores; hard/exclude modes remove stocks.",
            "- Backend, Stage1 source, candidate pool, portfolio methods, and feature mode are fixed in `code/src/config.py`.",
            f"- Current second-stage feature mode: `{SECOND_STAGE_FEATURE_MODE}`.",
            f"- Current pipeline softmax portfolio temperature: `{PORTFOLIO_SOFTMAX_TEMPERATURE}`.",
            f"- Current Stage2 model heads: `{sorted(STAGE2_MODEL_HEADS)}`.",
            "- All downloaded historical rows remain in train; supervised labels are naturally unavailable only for the latest five rows per stock.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def read_baseline_self_score() -> float | None:
    for score_path in [Path("test/result.csv"), Path("temp/tmp.csv")]:
        if not score_path.exists():
            continue
        try:
            df = pd.read_csv(score_path)
            if "Final Score" in df.columns and len(df) > 0:
                return float(df["Final Score"].iloc[-1])
        except Exception:
            continue
    return None


def parse_args(argv=None) -> argparse.Namespace:
    defaults = {
        "data_path": "./data",
        "provider": "baostock",
        "output_path": "./output/result.csv",
        "logs_dir": "./logs",
        "model_dir": "./model/improved_tabular",
        "experiments_path": "./experiments.md",
        "prediction_report_path": "./output/next_week_prediction.csv",
        "backend": "xgboost",
        "predict_only": False,
        "auto_train_if_missing": False,
        "n_folds": 8,
        "val_window": 5,
        "embargo_days": 5,
        "fold_step": 5,
        "min_train_days": 180,
        "max_iter": 20,
        "seed": 42,
        "candidate_size": 200,
        "stage1_source": "transformer",
        "stage1_score_path": None,
        "stage1_date_scope": "all",
        "transformer_model_root": "./model",
        "transformer_model_dirs": None,
        "transformer_device": "auto",
        "min_transformer_coverage": 0.80,
        "blacklist_path": "./data/blacklist.csv",
        "gate_rank_pct": 0.75,
        "gate_max_drawdown": 0.03,
        "selection_metric": "robust_score",
        "min_validation_win_rate": 0.65,
        "min_validation_worst_window": 0.0,
        "enable_per_stock_trees": False,
        "per_stock_min_samples": 80,
        "per_stock_max_models": 0,
    }
    defaults.update(PIPELINE_CONFIG)
    defaults["disable_per_stock_trees"] = not bool(defaults.pop("enable_per_stock_trees", False))
    defaults.pop("portfolio_methods", None)
    defaults.pop("second_stage_feature_mode", None)
    parser = argparse.ArgumentParser(description="Two-stage training and prediction; config.py supplies defaults.")
    parser.set_defaults(**defaults)
    parser.add_argument("--predict-only", action=argparse.BooleanOptionalAction,
                        default=defaults["predict_only"])
    parser.add_argument("--auto-train-if-missing", action=argparse.BooleanOptionalAction,
                        default=defaults["auto_train_if_missing"])
    for name in ("data_path", "output_path", "logs_dir", "model_dir", "experiments_path",
                 "prediction_report_path", "provider", "backend"):
        parser.add_argument("--" + name.replace("_", "-"), default=defaults[name])
    return parser.parse_args(argv)


def main() -> None:
    started_at = time.perf_counter()
    args = parse_args()
    if args.backend == "sklearn":
        args.backend = "sklearn"
    set_seed(args.seed)

    logs_dir = Path(args.logs_dir)
    model_dir = Path(args.model_dir)
    output_path = Path(args.output_path)
    logs_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    provider = get_data_provider(args.provider, args.data_path)
    raw_df = provider.load_price_data("train")
    print(
        f"Loaded train data: {len(raw_df)} rows, {raw_df[STOCK_COL].nunique()} stocks, "
        f"{raw_df[DATE_COL].min().date()}~{raw_df[DATE_COL].max().date()}"
    )

    bundle_path = model_dir / "model_bundle.pkl"
    config_path = selected_config_path(model_dir)
    if args.predict_only:
        if not bundle_path.exists() or not config_path.exists():
            if args.auto_train_if_missing:
                print("Saved model artifacts not found; running full training before prediction.")
                args.predict_only = False
            else:
                raise FileNotFoundError(
                    f"predict-only requires {bundle_path} and {config_path}. "
                    "Run training first or pass --auto-train-if-missing."
                )

    if args.predict_only:
        selected = load_selected_config(model_dir)
        apply_selected_config_to_args(args, selected)
        full_df, _ = build_feature_frame(raw_df, provider, args)
        final_bundle = joblib.load(bundle_path)
        result_df = write_latest_result(
            full_df=full_df,
            final_bundle=final_bundle,
            blend=dict(selected["blend"]),
            method=str(selected["portfolio_method"]),
            args=args,
            logs_dir=logs_dir,
            output_path=output_path,
        )
        print(f"Saved result to {output_path}")
        print(result_df.to_string(index=False))
        print(f"Pipeline elapsed seconds: {time.perf_counter() - started_at:.1f}")
        return

    full_df, feature_cols = build_feature_frame(raw_df, provider, args)
    feature_cols = infer_feature_columns(full_df)
    print(
        f"Second-stage feature mode: {SECOND_STAGE_FEATURE_MODE}; "
        f"{len(feature_cols)} feature(s): "
        f"({', '.join(feature_cols)})."
    )

    log_df, summary = run_walk_forward(full_df, feature_cols, args)
    log_path = logs_dir / "experiment_log.csv"
    summary_path = logs_dir / "experiment_summary.csv"
    log_df.to_csv(log_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    blend_name, method, blend, selected_summary = choose_final_config(
        summary,
        args.selection_metric,
        min_win_rate=args.min_validation_win_rate,
        min_worst_window=args.min_validation_worst_window,
    )
    print(f"Best validation config: {blend_name}+{method}")
    print(selected_summary.head(5).to_string(index=False))

    labeled = full_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL]).copy()
    final_bundle = fit_model_bundle(labeled, feature_cols, args.backend, args.seed, args.max_iter)
    if not args.disable_per_stock_trees:
        candidate_stock_ids = latest_stage1_candidate_stock_ids(full_df, int(args.candidate_size))
        max_models = int(args.per_stock_max_models)
        if max_models <= 0:
            max_models = len(candidate_stock_ids)
        print(
            f"Training per-stock raw trees for Stage1 candidates: "
            f"{min(len(candidate_stock_ids), max_models)} target stock(s), "
            f"min_samples={args.per_stock_min_samples}."
        )
        final_bundle.stock_models = fit_per_stock_tree_models(
            train_df=labeled,
            feature_cols=feature_cols,
            candidate_stock_ids=candidate_stock_ids,
            seed=args.seed,
            max_iter=args.max_iter,
            min_samples=int(args.per_stock_min_samples),
            max_models=max_models,
        )
        final_bundle.params["per_stock_tree_count"] = len(final_bundle.stock_models)
        final_bundle.params["per_stock_min_samples"] = int(args.per_stock_min_samples)
        final_bundle.params["per_stock_candidate_size"] = int(args.candidate_size)
        print(f"Trained {len(final_bundle.stock_models)} per-stock raw tree bundle(s).")
    joblib.dump(final_bundle, bundle_path)
    save_selected_config(model_dir, blend_name, method, blend, args)

    result_df = write_latest_result(
        full_df=full_df,
        final_bundle=final_bundle,
        blend=blend,
        method=method,
        args=args,
        logs_dir=logs_dir,
        output_path=output_path,
    )
    write_experiment_docs(
        Path(args.experiments_path),
        log_df=log_df,
        summary=selected_summary,
        result_df=result_df,
        baseline_score=None,
        output_path=output_path,
        selection_metric=args.selection_metric,
    )

    print(f"Saved result to {output_path}")
    print(result_df.to_string(index=False))
    print(f"Experiment log: {log_path}")
    print(f"Experiment summary: {summary_path}")
    print(f"Pipeline elapsed seconds: {time.perf_counter() - started_at:.1f}")


if __name__ == "__main__":
    main()
