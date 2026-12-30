#!/usr/bin/env python
"""Quick Stage2 parameter tuning script.

Uses existing Stage1 Transformer models to grid-search best Stage2 blend +
portfolio_method + softmax temperature combination.

Usage:
    python code/src/tune_stage2.py                    # full grid search
    python code/src/tune_stage2.py --quick             # reduced grid
    python code/src/tune_stage2.py --predict-only      # predict with best config
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

_SELF_DIR = Path(__file__).resolve().parent
if str(_SELF_DIR) not in sys.path:
    sys.path.insert(0, str(_SELF_DIR))

from config import config as project_config

PIPELINE_CONFIG = dict(project_config.get("improved_pipeline", {}))

from improved_pipeline import (
    BLEND_CONFIGS, EPS, DATE_COL, STOCK_COL, TARGET_COL, RANK_TARGET_COL,
    TOP_LABEL_COL, GATE_LABEL_COL, STAGE1_SCORE_COL,
    PORTFOLIO_METHODS, PORTFOLIO_SOFTMAX_TEMPERATURE,
    PORTFOLIO_SOFTMAX_MIN_TEMPERATURE, PORTFOLIO_MAX_WEIGHT,
    SECOND_STAGE_FEATURE_MODE,
    build_feature_frame, infer_feature_columns, add_stage1_scores,
    build_walk_forward_folds, fit_model_bundle, add_model_predictions,
    add_blend_score, apply_candidate_pool, apply_blacklist,
    evaluate_portfolio, load_blacklist, choose_final_config,
    write_latest_result, write_experiment_docs, save_selected_config,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage2 quick grid-search tuner")
    p.add_argument("--data-path", default=PIPELINE_CONFIG.get("data_path", "./data"))
    p.add_argument("--output-path", default=PIPELINE_CONFIG.get("output_path", "./output/result.csv"))
    p.add_argument("--logs-dir", default="./logs/tune_stage2")
    p.add_argument("--model-dir", default="./model/tune_stage2")
    p.add_argument("--experiments-path", default="./experiments_tune_stage2.md")
    p.add_argument("--prediction-report-path", default="./output/next_week_prediction.csv")
    p.add_argument("--backend", default=PIPELINE_CONFIG.get("backend", "xgboost"))
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--val-window", type=int, default=5)
    p.add_argument("--embargo-days", type=int, default=5)
    p.add_argument("--fold-step", type=int, default=15)
    p.add_argument("--min-train-days", type=int, default=180)
    p.add_argument("--max-iter", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--candidate-size", type=int, default=150)
    p.add_argument("--stage1-source", default="transformer")
    p.add_argument("--stage1-score-path", default=None)
    p.add_argument("--stage1-date-scope", default="all")
    p.add_argument("--transformer-model-root", default="./model")
    p.add_argument("--transformer-model-dirs", default=None)
    p.add_argument("--transformer-device", default="auto")
    p.add_argument("--min-transformer-coverage", type=float, default=0.80)
    p.add_argument("--blacklist-path", default="./data/blacklist.csv")
    p.add_argument("--gate-rank-pct", type=float, default=0.75)
    p.add_argument("--gate-max-drawdown", type=float, default=0.03)
    p.add_argument("--selection-metric", default="robust_score")
    p.add_argument("--min-validation-win-rate", type=float, default=0.50)
    p.add_argument("--min-validation-worst-window", type=float, default=-0.05)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--disable-per-stock-trees", action="store_true", default=True)
    p.add_argument("--per-stock-min-samples", type=int, default=80)
    p.add_argument("--per-stock-max-models", type=int, default=0)
    return p.parse_args()


def build_grid(quick: bool = False) -> List[Dict]:
    """Build the hyper-parameter grid to search."""
    if quick:
        blends = ["rank_only", "rank_gate"]
        methods = ["softmax_top5", "rank_score_weighted_top5", "capped_softmax_top5"]
        temps = [0.02, 0.05]
    else:
        blends = list(BLEND_CONFIGS.keys())
        methods = list(PORTFOLIO_METHODS)
        temps = [0.01, 0.02, 0.03, 0.05, 0.08]

    grid = []
    for blend_name in blends:
        for method in methods:
            for temp in temps:
                grid.append({
                    "blend_name": blend_name,
                    "portfolio_method": method,
                    "temperature": temp,
                })
    return grid


def modify_temperature(temp: float) -> None:
    """Temporarily override the softmax temperature."""
    import improved_pipeline as ip
    if isinstance(temp, str) and temp.lower() in {"auto", "adaptive"}:
        temp = 0.05
    ip.PORTFOLIO_SOFTMAX_TEMPERATURE = float(temp)
    ip.PORTFOLIO_SOFTMAX_MIN_TEMPERATURE = max(float(temp), 0.005)


def run_grid_search(
    full_df: pd.DataFrame,
    feature_cols: List[str],
    grid: List[Dict],
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run walk-forward validation for every grid point."""
    import improved_pipeline as ip

    labeled = full_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL]).copy()
    folds = build_walk_forward_folds(
        labeled[DATE_COL].unique(),
        n_folds=args.n_folds, val_window=args.val_window,
        min_train_days=args.min_train_days, embargo_days=args.embargo_days,
        fold_step=args.fold_step,
    )
    blacklist_rules = load_blacklist(args.blacklist_path)

    rows: List[Dict] = []
    for fold_idx, (train_dates, val_dates) in enumerate(folds, start=1):
        train_mask = labeled[DATE_COL].isin(train_dates)
        val_mask = labeled[DATE_COL].isin(val_dates)
        train_df = labeled.loc[train_mask].copy()
        val_df = labeled.loc[val_mask].copy()
        print(
            f"  Fold {fold_idx}: train {train_dates[0].date()}~{train_dates[-1].date()} "
            f"({len(train_df)} rows), val {val_dates[0].date()}~{val_dates[-1].date()} ({len(val_df)} rows)"
        )
        bundle = fit_model_bundle(
            train_df, feature_cols, args.backend, args.seed + fold_idx, args.max_iter
        )
        pred_df = add_model_predictions(bundle, val_df)

        for gp in grid:
            blend_name = gp["blend_name"]
            method = gp["portfolio_method"]
            temp = gp["temperature"]
            blend = BLEND_CONFIGS[blend_name]
            modify_temperature(temp)

            scored = add_blend_score(pred_df, blend)
            cand_size = 0 if args.stage1_source == "none" else args.candidate_size
            scored = apply_candidate_pool(scored, cand_size)
            scored = apply_blacklist(scored, blacklist_rules)

            metrics = evaluate_portfolio(scored, method)
            exp_name = f"{blend_name}+{method}_T{temp:.3f}"
            rows.append({
                "experiment_name": exp_name,
                "blend_name": blend_name,
                "portfolio_method": method,
                "temperature": temp,
                "fold": fold_idx,
                "backend": bundle.backend,
                "features_count": len(feature_cols),
                "validation_start": val_dates[0].strftime("%Y-%m-%d"),
                "validation_end": val_dates[-1].strftime("%Y-%m-%d"),
                "candidate_size": cand_size,
                **metrics,
            })

    modify_temperature(PORTFOLIO_SOFTMAX_TEMPERATURE)
    log_df = pd.DataFrame(rows)
    if log_df.empty:
        raise ValueError("walk-forward grid search produced no experiment rows")

    summary = (
        log_df.groupby("experiment_name")
        .agg(
            blend_name=("blend_name", "first"),
            portfolio_method=("portfolio_method", "first"),
            temperature=("temperature", "first"),
            backend=("backend", "last"),
            folds=("fold", "nunique"),
            portfolio_return=("portfolio_return", "mean"),
            portfolio_return_std=("portfolio_return_std", "mean"),
            max_drawdown=("max_drawdown", "min"),
            final_score=("final_score", "mean"),
            top1_hit=("top1_hit", "mean"),
            top3_hit=("top3_hit", "mean"),
            top5_hit=("top5_hit", "mean"),
            days=("days", "sum"),
        )
        .reset_index()
    )

    summary["win_rate"] = (
        log_df.groupby("experiment_name")["portfolio_return"]
        .apply(lambda s: (s > 0).mean()).values
    )
    summary["worst_window_score"] = (
        log_df.groupby("experiment_name")["final_score"].min().values
    )
    summary["worst_max_drawdown"] = (
        log_df.groupby("experiment_name")["max_drawdown"].min().values
    )

    ret_norm = (summary["portfolio_return"] - summary["portfolio_return"].min()) / (
        summary["portfolio_return"].max() - summary["portfolio_return"].min() + EPS
    )
    worst_norm = (summary["worst_window_score"] - summary["worst_window_score"].min()) / (
        summary["worst_window_score"].max() - summary["worst_window_score"].min() + EPS
    )
    summary["robust_score"] = 0.4 * ret_norm + 0.3 * worst_norm + 0.3 * summary["win_rate"]
    summary["selection_score"] = summary["robust_score"]
    summary = summary.sort_values("selection_score", ascending=False).reset_index(drop=True)
    return log_df, summary


def main() -> None:
    started_at = time.perf_counter()
    args = _parse_args()

    logs_dir = Path(args.logs_dir)
    model_dir = Path(args.model_dir)
    output_path = Path(args.output_path)
    logs_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load data -------------------------------------------------------
    from data_provider import get_data_provider
    provider = get_data_provider(PIPELINE_CONFIG.get("provider", "baostock"))
    raw_df = provider.load_price_data("train")
    print(f"Loaded {len(raw_df)} raw rows from data provider.")

    # ---- Build features + stage1 scores ----------------------------------
    full_df, feature_cols = build_feature_frame(raw_df, provider, args)
    feature_cols = infer_feature_columns(full_df)

    print(
        f"Feature mode: {SECOND_STAGE_FEATURE_MODE}; "
        f"{len(feature_cols)} feature(s): "
        f"({', '.join(feature_cols[:10])}...)"
    )

    if args.predict_only:
        selected_cfg = json.loads(
            (model_dir / "selected_config.json").read_text(encoding="utf-8")
        )
        blend = selected_cfg["blend"]
        method = selected_cfg["portfolio_method"]
        temp = selected_cfg.get("portfolio_softmax_temperature", 0.05)
        if isinstance(temp, str) and temp.lower() in {"auto", "adaptive"}:
            temp = PORTFOLIO_SOFTMAX_MIN_TEMPERATURE
        modify_temperature(float(temp))

        labeled = full_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL]).copy()
        bundle = fit_model_bundle(
            labeled, feature_cols, args.backend, args.seed, args.max_iter
        )
        joblib.dump(bundle, model_dir / "model_bundle.pkl")
        result_df = write_latest_result(
            full_df=full_df, final_bundle=bundle, blend=blend, method=method,
            args=args, logs_dir=logs_dir, output_path=output_path,
        )
        print(f"Saved result to {output_path}")
        print(result_df.to_string(index=False))
        print(f"Elapsed: {time.perf_counter() - started_at:.1f}s")
        return

    # ---- Grid search -----------------------------------------------------
    grid = build_grid(quick=args.quick)
    print(f"Searching {len(grid)} grid points across {args.n_folds} folds...")

    log_df, summary = run_grid_search(full_df, feature_cols, grid, args)

    log_df.to_csv(logs_dir / "experiment_log.csv", index=False, encoding="utf-8")
    summary.to_csv(logs_dir / "experiment_summary.csv", index=False, encoding="utf-8")

    # ---- Select best -----------------------------------------------------
    best = summary.iloc[0]
    blend_name = best["blend_name"]
    method = best["portfolio_method"]
    best_temp = best["temperature"]
    print(f"\nBest config: {blend_name}+{method}  T={best_temp:.3f}")
    print(f"  portfolio_return={best['portfolio_return']:.6f}")
    print(f"  final_score={best['final_score']:.6f}")
    print(f"  robust_score={best['robust_score']:.6f}")
    print(f"  win_rate={best['win_rate']:.3f}")
    print(f"  top5_hit={best['top5_hit']:.4f}")
    print(f"  worst_window={best['worst_window_score']:.6f}")

    top10 = summary.head(10)[
        ["experiment_name", "portfolio_return", "final_score", "robust_score",
         "win_rate", "top5_hit", "worst_window_score", "worst_max_drawdown"]
    ]
    print("\nTop 10:")
    print(top10.to_string(index=False))

    # ---- Train final model ------------------------------------------------
    modify_temperature(float(best_temp))
    blend = BLEND_CONFIGS[blend_name]
    labeled = full_df.dropna(subset=[TARGET_COL, RANK_TARGET_COL, TOP_LABEL_COL]).copy()
    final_bundle = fit_model_bundle(
        labeled, feature_cols, args.backend, args.seed, args.max_iter
    )
    joblib.dump(final_bundle, model_dir / "model_bundle.pkl")
    save_selected_config(model_dir, blend_name, method, blend, args)

    result_df = write_latest_result(
        full_df=full_df, final_bundle=final_bundle, blend=blend, method=method,
        args=args, logs_dir=logs_dir, output_path=output_path,
    )
    write_experiment_docs(
        Path(args.experiments_path),
        log_df=log_df, summary=summary, result_df=result_df,
        baseline_score=None, output_path=output_path,
        selection_metric=args.selection_metric,
    )

    print(f"\nSaved result to {output_path}")
    print(result_df.to_string(index=False))
    print(f"Experiment log: {logs_dir / 'experiment_log.csv'}")
    print(f"Experiment summary: {logs_dir / 'experiment_summary.csv'}")
    print(f"Pipeline elapsed: {time.perf_counter() - started_at:.1f}s")


if __name__ == "__main__":
    main()


