# historical_backtest_external.py
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


STRATEGIES = {
    "dynamic_softmax": {
        "mode": "dynamic_softmax_positive",
        "max_weight": 0.5,
        "temperature": None,
    },
    "dynamic_softmax_cap30": {
        "mode": "dynamic_softmax_positive",
        "max_weight": 0.3,
        "temperature": None,
    },
    "proportional_cap50": {
        "mode": "capped_proportional_positive",
        "max_weight": 0.5,
        "temperature": None,
    },
    "equal": {
        "mode": "equal_weight_topn",
        "max_weight": 1.0,
        "temperature": None,
    },
    "top1": {
        "mode": "top1",
        "max_weight": 1.0,
        "temperature": None,
    },
}


def find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"missing column, candidates={candidates}, actual={list(df.columns)}")


def normalize_code(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.extract(r"(\d{1,6})")[0]
        .fillna(s.astype(str))
        .str.zfill(6)
    )


def load_trading_dates(input_path: Path) -> list[pd.Timestamp]:
    df = pd.read_csv(input_path)
    date_col = find_col(df, ["日期", "date", "datetime"])
    dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
    return sorted(pd.Series(dates.dt.normalize().unique()).tolist())


def run_split(
    root: Path,
    input_path: Path,
    split_dir: Path,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    split_script = root / "code" / "src" / "scripts" / "split_train_test.py"
    cmd = [
        sys.executable,
        str(split_script),
        "--input",
        str(input_path),
        "--output-dir",
        str(split_dir),
        "--train-start",
        train_start.strftime("%Y-%m-%d"),
        "--train-end",
        train_end.strftime("%Y-%m-%d"),
        "--test-start",
        test_start.strftime("%Y-%m-%d"),
        "--test-end",
        test_end.strftime("%Y-%m-%d"),
    ]
    subprocess.run(cmd, cwd=root, check=True)


def score_prediction(pred_path: Path, test_path: Path) -> tuple[float, int, float, str]:
    pred = pd.read_csv(pred_path)
    test = pd.read_csv(test_path)

    pred_code_col = find_col(pred, ["stock_id", "股票代码"])
    pred_weight_col = find_col(pred, ["weight", "权重"])
    test_code_col = find_col(test, ["股票代码", "stock_id"])
    test_date_col = find_col(test, ["日期", "date", "datetime"])
    open_col = find_col(test, ["开盘", "open"])

    pred = pred[[pred_code_col, pred_weight_col]].copy()
    pred.columns = ["stock_id", "weight"]
    pred["stock_id"] = normalize_code(pred["stock_id"])
    pred["weight"] = pd.to_numeric(pred["weight"], errors="coerce").fillna(0.0)

    if len(pred) > 5:
        raise ValueError(f"prediction has more than 5 rows: {len(pred)}")
    if pred["weight"].sum() > 1.0 + 1e-9:
        raise ValueError(f"weight sum > 1: {pred['weight'].sum()}")

    test = test[[test_code_col, test_date_col, open_col]].copy()
    test.columns = ["stock_id", "date", "open"]
    test["stock_id"] = normalize_code(test["stock_id"])
    test["date"] = pd.to_datetime(test["date"], errors="coerce")
    test["open"] = pd.to_numeric(test["open"], errors="coerce")
    test = test.dropna(subset=["date", "open"]).sort_values(["stock_id", "date"])

    rows = []
    for stock_id, group in test[test["stock_id"].isin(pred["stock_id"])].groupby("stock_id"):
        tail = group.tail(5)
        if len(tail) < 2:
            continue
        ret = (tail.iloc[-1]["open"] - tail.iloc[0]["open"]) / tail.iloc[0]["open"]
        rows.append({"stock_id": stock_id, "return": float(ret)})

    returns = pd.DataFrame(rows)
    merged = pred.merge(returns, on="stock_id", how="inner")
    score = float((merged["return"] * merged["weight"]).sum()) if not merged.empty else 0.0
    stocks = ",".join(pred["stock_id"].tolist())
    return score, int(len(pred)), float(pred["weight"].sum()), stocks


def max_drawdown(returns: list[float]) -> float:
    if not returns:
        return 0.0
    equity = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    peak = np.maximum.accumulate(equity)
    drawdown = equity / (peak + 1e-12) - 1.0
    return float(drawdown.min())


def import_predict_module(root: Path):
    src_dir = root / "code" / "src"
    sys.path.insert(0, str(src_dir))
    os.chdir(root)
    return importlib.import_module("predict")


def run_predict_for_strategy(
    predict_mod,
    root: Path,
    split_dir: Path,
    output_dir: Path,
    strategy: dict,
    decimals: int,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    predict_mod.DATA_DIR = str(split_dir)
    predict_mod.OUTPUT_DIR = str(output_dir)
    predict_mod.MODEL_DIR = str(root / "model")

    predict_mod.PORTFOLIO_WEIGHT_MODE = strategy["mode"]
    predict_mod.PORTFOLIO_MAX_WEIGHT = float(strategy["max_weight"])
    predict_mod.PORTFOLIO_SCORE_TEMPERATURE = strategy["temperature"]
    predict_mod.PORTFOLIO_WEIGHT_DECIMALS = int(decimals)

    predict_mod.main()
    return output_dir / "result.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=r"./",
    )
    parser.add_argument("--input", default="data/stock_data.csv")
    parser.add_argument("--train-start", default="2023-01-01")
    parser.add_argument("--backtest-start", default=None)
    parser.add_argument("--backtest-end", default=None)
    parser.add_argument("--test-window", type=int, default=5)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--last-windows", type=int, default=30)
    parser.add_argument("--embargo-days", type=int, default=5)
    parser.add_argument(
        "--strategies",
        default="dynamic_softmax,proportional_cap50,equal,top1",
    )
    parser.add_argument("--weight-decimals", type=int, default=6)
    parser.add_argument("--work-dir", default=None)
    parser.set_defaults(project_root=str(Path(__file__).resolve().parent))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "GRU+Xgboost" in str(args.project_root):
        args.project_root = str(Path(__file__).resolve().parent)
    root = Path(args.project_root).resolve()
    input_path = (root / args.input).resolve()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    work_dir = Path(args.work_dir) if args.work_dir else Path(tempfile.gettempdir()) / f"bg_backtest_{run_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    dates = load_trading_dates(input_path)
    start_bound = pd.to_datetime(args.backtest_start).normalize() if args.backtest_start else None
    end_bound = pd.to_datetime(args.backtest_end).normalize() if args.backtest_end else None

    indices = []
    for i in range(1, len(dates) - args.test_window + 1, args.step):
        test_start = dates[i]
        test_end = dates[i + args.test_window - 1]
        if start_bound is not None and test_start < start_bound:
            continue
        if end_bound is not None and test_end > end_bound:
            continue
        indices.append(i)

    if args.last_windows and len(indices) > args.last_windows:
        indices = indices[-args.last_windows :]

    strategy_names = [x.strip() for x in args.strategies.split(",") if x.strip()]
    for name in strategy_names:
        if name not in STRATEGIES:
            raise ValueError(f"unknown strategy={name}, available={sorted(STRATEGIES)}")

    predict_mod = import_predict_module(root)
    train_start = pd.to_datetime(args.train_start).normalize()

    rows = []
    for n, i in enumerate(indices, start=1):
        train_end_idx = i - args.embargo_days - 1
        if train_end_idx < 0:
            continue
        train_end = dates[train_end_idx]
        test_start = dates[i]
        test_end = dates[i + args.test_window - 1]

        split_dir = work_dir / f"window_{n:03d}" / "split"
        run_split(root, input_path, split_dir, train_start, train_end, test_start, test_end)

        for strategy_name in strategy_names:
            output_dir = work_dir / f"window_{n:03d}" / strategy_name / "output"
            pred_path = run_predict_for_strategy(
                predict_mod,
                root,
                split_dir,
                output_dir,
                STRATEGIES[strategy_name],
                args.weight_decimals,
            )
            score, positions, weight_sum, stocks = score_prediction(pred_path, split_dir / "test.csv")
            rows.append(
                {
                    "window": n,
                    "strategy": strategy_name,
                    "train_end": train_end.strftime("%Y-%m-%d"),
                    "test_start": test_start.strftime("%Y-%m-%d"),
                    "test_end": test_end.strftime("%Y-%m-%d"),
                    "score": score,
                    "positions": positions,
                    "weight_sum": weight_sum,
                    "stocks": stocks,
                }
            )
            print(
                f"[{n:03d}] {strategy_name:24s} "
                f"{test_start.date()}~{test_end.date()} score={score:.6f}"
            )

    detail = pd.DataFrame(rows)
    detail_path = work_dir / "historical_backtest_detail.csv"
    summary_path = work_dir / "historical_backtest_summary.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

    summary = (
        detail.groupby("strategy")
        .agg(
            count=("score", "count"),
            mean_score=("score", "mean"),
            std_score=("score", "std"),
            median_score=("score", "median"),
            worst_window_score=("score", "min"),
            max_score=("score", "max"),
            win_rate=("score", lambda x: float((x > 0).mean())),
            max_drawdown=("score", lambda x: max_drawdown(list(x))),
            avg_positions=("positions", "mean"),
            avg_weight_sum=("weight_sum", "mean"),
        )
        .reset_index()
    )
    summary["std_score"] = summary["std_score"].fillna(0.0)
    summary["selection_score"] = (
        summary["mean_score"]
        - 0.5 * summary["std_score"]
        + 0.2 * summary["worst_window_score"]
    )
    summary = summary.sort_values("selection_score", ascending=False)
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n=== Summary ===")
    print(summary)
    print(f"\nDetail:  {detail_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
