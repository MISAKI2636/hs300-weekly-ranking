#!/usr/bin/env python
"""Conservative multi-round Stage2 parameter tuning script.

Uses pre-trained Stage1 Transformer models to grid-search the best
Stage2 hyperparameters for a conservative (tech-downturn-resistant) portfolio.

Key features over tune_stage2.py:
- Multi-round backtesting with date-based data cutoffs to prevent leakage
- Extended search: blend, candidate_size, gate_max_drawdown, temperature, method
- Conservative scoring that penalises drawdown and rewards stability
- Re-uses mature improved_pipeline.py core functions

Usage:
    python code/src/tune_stage2_conservative.py --quick
    python code/src/tune_stage2_conservative.py
    python code/src/tune_stage2_conservative.py --predict-only ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_SELF_DIR = Path(__file__).resolve().parent
if str(_SELF_DIR) not in sys.path:
    sys.path.insert(0, str(_SELF_DIR))

from config import config as project_config

PIPELINE_CONFIG = dict(project_config.get("improved_pipeline", {}))

import improved_pipeline as ip

from improved_pipeline import (
    BLEND_CONFIGS,
    DATE_COL,
    EPS,
    PORTFOLIO_METHODS,
    PORTFOLIO_SOFTMAX_TEMPERATURE,
    RANK_TARGET_COL,
    STOCK_COL,
    TARGET_COL,
    TOP_LABEL_COL,
    build_feature_frame,
    fit_model_bundle,
    infer_feature_columns,
    save_selected_config,
    write_latest_result,
)

# ── Parameter grids ────────────────────────────────────────────────────────

CONSERVATIVE_BLENDS = [
    "rank_gate",
    "gate_pos",
    "precision_gate_only",
    "stage1_rank_gate",
]

CONSERVATIVE_BLENDS_EXTENDED = CONSERVATIVE_BLENDS + [
    "stage1_stacked_balanced",
    "stage1_pos_gate",
    "rank_pos_return",
]

CONSERVATIVE_BLENDS_QUICK = ["rank_gate", "precision_gate_only"]

CONSERVATIVE_CANDIDATE_SIZES = [50, 80, 100, 150]
CANDIDATE_SIZES_QUICK = [80, 150]

CONSERVATIVE_GATE_DRAWDOWNS = [0.02, 0.03, 0.05]
GATE_DRAWDOWNS_QUICK = [0.03, 0.05]

CONSERVATIVE_TEMPERATURES = [0.02, 0.03, 0.05, 0.08]
TEMPERATURES_QUICK = [0.03, 0.08]

CONSERVATIVE_METHODS = [
    "capped_softmax_top5",
    "rank_decay_top5",
    "equal_top5",
    "linear_positive_top5",
]
METHODS_QUICK = ["capped_softmax_top5", "equal_top5"]


# ── Multi-round backtest configuration ─────────────────────────────────────

@dataclass
class BacktestRound:
    name: str
    data_end_date: str
    stage1_model_dir: str


ROUNDS: List[BacktestRound] = [
    BacktestRound(
        name="round1_cutoff_20260608",
        data_end_date="2026-06-08",
        stage1_model_dir="./model/2023.1.1-2026.6.8训练/60_158+39",
    ),
    BacktestRound(
        name="round2_cutoff_20260619",
        data_end_date="2026-06-19",
        stage1_model_dir="./model/2023.1.1-2026.6.19训练/60_158+39",
    ),
    BacktestRound(
        name="round3_cutoff_20260626",
        data_end_date="2026-06-26",
        stage1_model_dir="./model/2023.11-2026.6.26训练/60_158+39",
    ),
]

FINAL_ROUND = BacktestRound(
    name="final_predict",
    data_end_date="2026-07-31",
    stage1_model_dir="./model/60_158+39",
)




# ── Conservative scoring ───────────────────────────────────────────────────

def compute_conservative_score(metrics: Dict[str, float]) -> float:
    """Conservative score that penalises drawdown and rewards stability.

    Weights tilted away from raw return toward risk-adjusted metrics.
    """
    portfolio_return = float(metrics.get("portfolio_return", 0))
    win_rate = float(metrics.get("win_rate", 0))
    worst_window = float(metrics.get("worst_window_score", -1.0))
    worst_drawdown = float(metrics.get("worst_max_drawdown", -1.0))
    top5_hit = float(metrics.get("top5_hit", 0))
    sharpe_val = float(metrics.get("sharpe", 0))
    return_std = float(metrics.get("portfolio_return_std", 1.0))

    if abs(sharpe_val) < 1e-9 and return_std > EPS:
        sharpe_val = portfolio_return / max(return_std, 0.001)

    wd_clamped = max(worst_drawdown, -0.15)
    ww_clamped = max(worst_window, -0.15)

    score = (
        0.20 * ww_clamped
        + 0.20 * wd_clamped
        + 0.25 * win_rate
        + 0.15 * portfolio_return
        + 0.10 * max(sharpe_val, -1.0)
        + 0.10 * top5_hit
    )
    return float(score)


def _override_module_attr(module, attr_name: str, value: Any) -> Any:
    prev = getattr(module, attr_name, None)
    setattr(module, attr_name, value)
    return prev


# ── Single-combo walk-forward ──────────────────────────────────────────────

def run_single_combo(
    full_df: pd.DataFrame,
    feature_cols: List[str],
    base_args: argparse.Namespace,
    blend_name: str,
    method: str,
    candidate_size: int,
    gate_max_drawdown: float,
    temperature: float,
) -> Dict[str, Any]:
    """Run walk-forward for ONE parameter combination."""
    prev_temperature = _override_module_attr(
        ip, "PORTFOLIO_SOFTMAX_TEMPERATURE", temperature
    )
    prev_methods = _override_module_attr(
        ip, "PORTFOLIO_METHODS", [method]
    )

    saved_enabled = PIPELINE_CONFIG.get("enabled_blends", None)
    PIPELINE_CONFIG["enabled_blends"] = [blend_name]

    args = deepcopy(base_args)
    args.candidate_size = candidate_size
    args.gate_max_drawdown = gate_max_drawdown

    try:
        log_df, summary = ip.run_walk_forward(full_df, feature_cols, args)
        if summary is None or len(summary) == 0:
            return {"experiment_name": f"{blend_name}+{method}",
                    "error": "no results", "conservative_score": -999.0}

        row = summary.iloc[0].to_dict()
        row["conservative_score"] = compute_conservative_score(row)
        row["blend_name"] = blend_name
        row["portfolio_method"] = method
        row["candidate_size"] = candidate_size
        row["gate_max_drawdown"] = gate_max_drawdown
        row["temperature"] = temperature
        return row
    finally:
        _override_module_attr(ip, "PORTFOLIO_SOFTMAX_TEMPERATURE", prev_temperature)
        _override_module_attr(ip, "PORTFOLIO_METHODS", prev_methods)
        if saved_enabled is not None:
            PIPELINE_CONFIG["enabled_blends"] = saved_enabled
        elif "enabled_blends" in PIPELINE_CONFIG:
            del PIPELINE_CONFIG["enabled_blends"]


# ── Multi-round grid search ────────────────────────────────────────────────

def run_multi_round_search(
    raw_df: pd.DataFrame,
    base_args: argparse.Namespace,
    quick: bool = False,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """Run grid search across all rounds and all parameter combos."""
    blends = CONSERVATIVE_BLENDS_QUICK if quick else CONSERVATIVE_BLENDS_EXTENDED
    candidate_sizes = CANDIDATE_SIZES_QUICK if quick else CONSERVATIVE_CANDIDATE_SIZES
    gate_drawdowns = GATE_DRAWDOWNS_QUICK if quick else CONSERVATIVE_GATE_DRAWDOWNS
    temperatures = TEMPERATURES_QUICK if quick else CONSERVATIVE_TEMPERATURES
    methods = METHODS_QUICK if quick else CONSERVATIVE_METHODS

    total = (len(blends) * len(candidate_sizes) * len(gate_drawdowns)
             * len(temperatures) * len(methods))
    print(f"Grid: {len(blends)} blends x {len(candidate_sizes)} cand "
          f"x {len(gate_drawdowns)} gate_dd x {len(temperatures)} temp "
          f"x {len(methods)} methods = {total}/round")

    all_results: List[Dict] = []
    round_bests: List[Dict] = []

    from data_provider import get_data_provider
    provider = get_data_provider(
        PIPELINE_CONFIG.get("provider", "baostock"),
        PIPELINE_CONFIG.get("data_path", "./data"),
    )

    for round_idx, round_cfg in enumerate(ROUNDS):
        t0 = time.perf_counter()
        print(f"\n{'='*60}")
        print(f"Round {round_idx+1}/{len(ROUNDS)}: {round_cfg.name}")
        print(f"  Cutoff: {round_cfg.data_end_date}  "
              f"Model: {round_cfg.stage1_model_dir}")
        print(f"{'='*60}")

        cutoff = pd.Timestamp(round_cfg.data_end_date)
        round_raw = raw_df[raw_df[DATE_COL] <= cutoff].copy()
        if len(round_raw) == 0:
            print("  SKIP: no data")
            continue

        dates = sorted(round_raw[DATE_COL].unique())
        print(f"  {len(round_raw)} rows, {len(dates)} days "
              f"({dates[0].date()} ~ {dates[-1].date()})")

        round_args = deepcopy(base_args)
        round_args.transformer_model_dirs = round_cfg.stage1_model_dir
        round_args.transformer_model_root = str(
            Path(round_cfg.stage1_model_dir).parent.parent
        )

        full_df, feature_cols = build_feature_frame(
            round_raw, provider, round_args
        )
        feature_cols = infer_feature_columns(full_df)
        print(f"  {len(feature_cols)} features")

        combo_n = 0
        for blend_name in blends:
            if blend_name not in BLEND_CONFIGS:
                continue
            for method in methods:
                for cs in candidate_sizes:
                    for gd in gate_drawdowns:
                        for temp in temperatures:
                            combo_n += 1
                            label = (
                                f"R{round_idx+1}_{blend_name}_{method}_"
                                f"c{cs}_dd{gd:.2f}_T{temp:.3f}"
                            )
                            try:
                                metrics = run_single_combo(
                                    full_df, feature_cols, round_args,
                                    blend_name, method, cs, gd, temp,
                                )
                                metrics["round"] = round_cfg.name
                                metrics["round_idx"] = round_idx
                                metrics["data_cutoff"] = round_cfg.data_end_date
                                all_results.append(metrics)
                                cs_val = metrics.get("conservative_score", "?")
                                if isinstance(cs_val, float):
                                    print(f"  [{combo_n}/{total}] {label} "
                                          f"cs={cs_val:.6f}")
                            except Exception as exc:
                                print(f"  [{combo_n}/{total}] {label} ERR: {exc}")
                                all_results.append({
                                    "experiment_name": label,
                                    "round": round_cfg.name,
                                    "blend_name": blend_name,
                                    "portfolio_method": method,
                                    "candidate_size": cs,
                                    "gate_max_drawdown": gd,
                                    "temperature": temp,
                                    "error": str(exc),
                                    "conservative_score": -999.0,
                                })

        # Round summary
        rdf = pd.DataFrame([r for r in all_results
                            if r.get("round") == round_cfg.name])
        if len(rdf) > 0 and "conservative_score" in rdf.columns:
            rdf = rdf.sort_values("conservative_score", ascending=False)
            best_row = rdf.iloc[0].to_dict()
            print(f"\n  Round best: {best_row.get('experiment_name')} "
                  f"cs={best_row.get('conservative_score', 'N/A')}")
            round_bests.append(best_row)

        print(f"  Time: {time.perf_counter() - t0:.0f}s")

    all_df = pd.DataFrame(all_results)
    return all_df, round_bests


# ── Predict-only mode ──────────────────────────────────────────────────────

def predict_with_config(
    raw_df: pd.DataFrame,
    base_args: argparse.Namespace,
    blend_name: str,
    method: str,
    candidate_size: int,
    gate_max_drawdown: float,
    temperature: float,
    output_path: Path,
    model_dir: Path,
    logs_dir: Path,
) -> pd.DataFrame:
    """Train final model with best config and output result.csv."""
    print(f"Final training: blend={blend_name} method={method} "
          f"cand={candidate_size} gate_dd={gate_max_drawdown} T={temperature}")

    prev_temp = _override_module_attr(
        ip, "PORTFOLIO_SOFTMAX_TEMPERATURE", temperature
    )

    args = deepcopy(base_args)
    args.candidate_size = candidate_size
    args.gate_max_drawdown = gate_max_drawdown
    args.transformer_model_dirs = FINAL_ROUND.stage1_model_dir
    args.transformer_model_root = str(
        Path(FINAL_ROUND.stage1_model_dir).parent.parent
    )

    from data_provider import get_data_provider
    provider = get_data_provider(
        PIPELINE_CONFIG.get("provider", "baostock"),
        PIPELINE_CONFIG.get("data_path", "./data"),
    )

    try:
        full_df, feature_cols = build_feature_frame(raw_df, provider, args)
        feature_cols = infer_feature_columns(full_df)
        print(f"Features: {len(feature_cols)}")

        blend = BLEND_CONFIGS[blend_name]
        labeled = full_df.dropna(
            subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL]
        ).copy()
        bundle = fit_model_bundle(
            labeled, feature_cols, args.backend, args.seed, args.max_iter
        )

        model_dir.mkdir(parents=True, exist_ok=True)
        import joblib
        joblib.dump(bundle, model_dir / "model_bundle.pkl")
        save_selected_config(model_dir, blend_name, method, blend, args)

        result_df = write_latest_result(
            full_df=full_df, final_bundle=bundle, blend=blend,
            method=method, args=args, logs_dir=logs_dir,
            output_path=output_path,
        )
        print(f"Saved result to {output_path}")
        print(result_df.to_string(index=False))
        return result_df
    finally:
        _override_module_attr(
            ip, "PORTFOLIO_SOFTMAX_TEMPERATURE", prev_temp
        )


# ── CLI ────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Conservative multi-round Stage2 tuner")
    p.add_argument("--data-path", default=PIPELINE_CONFIG.get("data_path", "./data"))
    p.add_argument("--output-path", default=PIPELINE_CONFIG.get("output_path", "./output/result.csv"))
    p.add_argument("--logs-dir", default="./logs/tune_conservative")
    p.add_argument("--model-dir", default="./model/tune_conservative")
    p.add_argument("--experiments-path", default="./experiments_conservative.md")
    p.add_argument("--backend", default=PIPELINE_CONFIG.get("backend", "xgboost"))
    p.add_argument("--n-folds", type=int, default=PIPELINE_CONFIG.get("n_folds", 10))
    p.add_argument("--val-window", type=int, default=PIPELINE_CONFIG.get("val_window", 5))
    p.add_argument("--embargo-days", type=int, default=PIPELINE_CONFIG.get("embargo_days", 5))
    p.add_argument("--fold-step", type=int, default=PIPELINE_CONFIG.get("fold_step", 15))
    p.add_argument("--min-train-days", type=int, default=PIPELINE_CONFIG.get("min_train_days", 180))
    p.add_argument("--max-iter", type=int, default=PIPELINE_CONFIG.get("max_iter", 60))
    p.add_argument("--seed", type=int, default=PIPELINE_CONFIG.get("seed", 42))
    p.add_argument("--stage1-source", default="transformer")
    p.add_argument("--transformer-model-root", default="./model")
    p.add_argument("--transformer-model-dirs", default=None)
    p.add_argument("--transformer-device", default="auto")
    p.add_argument("--candidate-size", type=int, default=150)
    p.add_argument("--gate-rank-pct", type=float, default=0.75)
    p.add_argument("--gate-max-drawdown", type=float, default=0.03)
    p.add_argument("--blacklist-path", default="./data/blacklist.csv")
    p.add_argument("--selection-metric", default="robust_score")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--disable-per-stock-trees", action="store_true", default=True)
    p.add_argument("--per-stock-min-samples", type=int, default=80)
    p.add_argument("--per-stock-max-models", type=int, default=0)
    p.add_argument("--blend", default=None, help="Blend for --predict-only")
    p.add_argument("--method", default=None, help="Method for --predict-only")
    p.add_argument("--temperature", type=float, default=None, help="Temp for --predict-only")
    return p.parse_args()

# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    started_at = time.perf_counter()
    args = _parse_args()

    data_path = Path(args.data_path)
    stock_csv = data_path / "stock_data.csv"
    if not stock_csv.exists():
        stock_csv = data_path / "train.csv"
    if not stock_csv.exists():
        raise FileNotFoundError(
            f"No stock data found. Expected stock_data.csv or train.csv in {data_path}"
        )

    from data_provider import normalize_price_frame
    raw_df = normalize_price_frame(pd.read_csv(stock_csv, dtype={"股票代码": str}))
    print(f"Loaded {len(raw_df)} rows from {stock_csv}")
    print(f"  Dates: {raw_df[DATE_COL].min().date()} ~ {raw_df[DATE_COL].max().date()}")
    print(f"  Stocks: {raw_df[STOCK_COL].nunique()}")

    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Predict-only ────────────────────────────────────────────────
    if args.predict_only:
        blend_name = args.blend or "rank_gate"
        method = args.method or "capped_softmax_top5"
        temp = args.temperature or 0.03
        predict_with_config(
            raw_df, args, blend_name, method,
            args.candidate_size, args.gate_max_drawdown, temp,
            output_path, model_dir, logs_dir,
        )
        print(f"Elapsed: {time.perf_counter() - started_at:.1f}s")
        return

    # ── Grid search ─────────────────────────────────────────────────
    all_df, round_bests = run_multi_round_search(raw_df, args, quick=args.quick)
    all_df.to_csv(logs_dir / "all_combos.csv", index=False, encoding="utf-8")

    group_cols = ["blend_name", "portfolio_method", "candidate_size",
                   "gate_max_drawdown", "temperature"]
    available = [c for c in group_cols if c in all_df.columns]

    if available and len(all_df) > 0:
        cross = all_df.groupby(available, dropna=False).agg(
            conservative_score_mean=("conservative_score", "mean"),
            conservative_score_std=("conservative_score", "std"),
            n_rounds=("round_idx", "nunique"),
            portfolio_return_mean=("portfolio_return", "mean"),
            win_rate_mean=("win_rate", "mean"),
            worst_drawdown_mean=("worst_max_drawdown", "mean"),
            top5_hit_mean=("top5_hit", "mean"),
        ).reset_index()
        cross = cross.sort_values("conservative_score_mean", ascending=False)
        cross.to_csv(logs_dir / "cross_round_ranking.csv", index=False, encoding="utf-8")

        print(f"\n{'='*60}")
        print("CROSS-ROUND RANKING (avg conservative_score)")
        print(f"{'='*60}")
        print(cross.head(20).to_string(index=False))

        best_row = cross.iloc[0]
        print(f"\nBEST CONSERVATIVE CONFIG:")
        print(f"  blend={best_row['blend_name']} method={best_row['portfolio_method']}")
        print(f"  candidate_size={int(best_row['candidate_size'])}")
        print(f"  gate_max_dd={best_row['gate_max_drawdown']:.3f}")
        print(f"  temperature={best_row['temperature']:.3f}")
        print(f"  score(cross-round)={best_row['conservative_score_mean']:.6f}")
        print(f"  avg_return={best_row['portfolio_return_mean']:.6f}")
        print(f"  avg_win_rate={best_row['win_rate_mean']:.3f}")

        best_cfg = {
            "blend_name": str(best_row["blend_name"]),
            "portfolio_method": str(best_row["portfolio_method"]),
            "candidate_size": int(best_row["candidate_size"]),
            "gate_max_drawdown": float(best_row["gate_max_drawdown"]),
            "portfolio_softmax_temperature": float(best_row["temperature"]),
            "conservative_score_cross_round": float(best_row["conservative_score_mean"]),
            "search_mode": "quick" if args.quick else "full",
        }
        with open(logs_dir / "best_conservative_config.json", "w", encoding="utf-8") as f:
            json.dump(best_cfg, f, indent=2, ensure_ascii=False)
        print(f"\nSaved: {logs_dir / 'best_conservative_config.json'}")

    if round_bests:
        pd.DataFrame(round_bests).to_csv(
            logs_dir / "round_bests.csv", index=False, encoding="utf-8"
        )

    print(f"\nResults saved to: {logs_dir}")
    print(f"Total elapsed: {time.perf_counter() - started_at:.1f}s")


if __name__ == "__main__":
    main()

