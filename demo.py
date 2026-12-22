"""Offline end-to-end check on generated series. No market data required."""
from pathlib import Path
import subprocess
import tempfile
from decimal import Decimal
import os
import sys
import pandas as pd
import numpy as np


def generate(dest, periods=240):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=periods)
    frames = []
    for i in range(16):
        n = len(dates)
        price = 25 * np.exp(np.cumsum(rng.normal(0, .018, n)))
        close = price * np.exp(rng.normal(0, .007, n))
        high = np.maximum(price, close) * 1.005
        low = np.minimum(price, close) * .995
        prev = np.r_[price[0], close[:-1]]
        volume = rng.integers(5000, 50000, n)
        frames.append(pd.DataFrame({
            "股票代码": f"{900000+i}", "日期": dates, "开盘": price, "收盘": close,
            "最高": high, "最低": low, "成交量": volume, "成交额": volume * price,
            "振幅": (high-low)/prev*100, "涨跌额": close-prev,
            "换手率": rng.uniform(1,4,n), "涨跌幅": (close/prev-1)*100,
        }))
    pd.concat(frames).to_csv(dest, index=False, encoding="utf-8")


def run():
    script = Path(__file__).resolve().parent / "code/src/improved_pipeline.py"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "data").mkdir()
        generate(root / "data/train.csv")
        cmd = [sys.executable, "-B", "-X", "utf8", str(script), "--backend", "xgboost",
               "--stage1-source", "tabular", "--candidate-size", "12",
               "--n-folds", "2", "--max-iter", "5"]
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run(cmd, cwd=root, check=True, env=env)
        result = root / "output/result.csv"
        first = result.read_bytes()
        result.unlink()
        subprocess.run(cmd + ["--predict-only"], cwd=root, check=True, env=env)
        assert result.read_bytes() == first
        df = pd.read_csv(result, dtype=str)
        assert 1 <= len(df) <= 5 and df.stock_id.is_unique
        assert all(Decimal(w) >= 0 for w in df.weight) and sum(map(Decimal,df.weight)) == 1
        print("PASS | synthetic input | train and reload agree | total weight 1")


if __name__ == "__main__":
    run()
