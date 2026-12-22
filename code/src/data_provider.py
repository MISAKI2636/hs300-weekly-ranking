from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


PRICE_COLUMNS = [
    "股票代码",
    "日期",
    "开盘",
    "收盘",
    "最高",
    "最低",
    "成交量",
    "成交额",
    "振幅",
    "涨跌额",
    "换手率",
    "涨跌幅",
]


def normalize_stock_code(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.replace("sh.", "", regex=False)
        .str.replace("sz.", "", regex=False)
        .str.zfill(6)
    )


def normalize_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(PRICE_COLUMNS[:2]) - set(df.columns)
    if missing:
        raise ValueError(f"price data missing required columns: {sorted(missing)}")

    out = df.copy()
    out["股票代码"] = normalize_stock_code(out["股票代码"])
    out["日期"] = pd.to_datetime(out["日期"], errors="coerce")
    out = out.dropna(subset=["日期", "股票代码"]).copy()

    for col in PRICE_COLUMNS[2:]:
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out[PRICE_COLUMNS].sort_values(["股票代码", "日期"]).reset_index(drop=True)


@dataclass
class DataProvider:
    data_path: str = "./data"

    def load_price_data(self, split: str = "train") -> pd.DataFrame:
        raise NotImplementedError

    def load_hs300_stocks(self) -> pd.DataFrame:
        path = Path(self.data_path) / "hs300_stock_list.csv"
        if not path.exists():
            return pd.DataFrame(columns=["code"])
        df = pd.read_csv(path, dtype=str)
        code_col = "code" if "code" in df.columns else "股票代码" if "股票代码" in df.columns else None
        if code_col is not None:
            df["stock_id"] = normalize_stock_code(df[code_col])
        return df

    def load_index_data(self) -> pd.DataFrame:
        return pd.DataFrame()

    def load_optional_sentiment(self) -> pd.DataFrame:
        path = Path(self.data_path) / "news_features.csv"
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path, dtype={"股票代码": str, "stock_id": str})
        code_col = "股票代码" if "股票代码" in df.columns else "stock_id" if "stock_id" in df.columns else None
        date_col = "日期" if "日期" in df.columns else "date" if "date" in df.columns else None
        if code_col is None or date_col is None:
            return pd.DataFrame()
        df["股票代码"] = normalize_stock_code(df[code_col])
        df["日期"] = pd.to_datetime(df[date_col], errors="coerce")
        return df.dropna(subset=["日期", "股票代码"]).copy()


@dataclass
class LocalCsvProvider(DataProvider):
    def load_price_data(self, split: str = "train") -> pd.DataFrame:
        file_name = f"{split}.csv" if not split.endswith(".csv") else split
        path = Path(self.data_path) / file_name
        if not path.exists():
            raise FileNotFoundError(f"price data file not found: {path}")
        return normalize_price_frame(pd.read_csv(path, dtype={"股票代码": str}))


@dataclass
class BaostockProvider(LocalCsvProvider):
    """Current baseline stores Baostock downloads as local CSV files."""


@dataclass
class TushareProvider(LocalCsvProvider):
    token: Optional[str] = None

    def __post_init__(self) -> None:
        if self.token is None:
            self.token = os.environ.get("TUSHARE_TOKEN")

    def load_price_data(self, split: str = "train") -> pd.DataFrame:
        # Tushare online fetching is intentionally optional. If no token is
        # configured, keep the current CSV workflow runnable.
        if not self.token:
            print("TUSHARE_TOKEN is not set; falling back to local CSV data.")
            return super().load_price_data(split=split)

        try:
            import tushare as ts  # type: ignore
        except Exception:
            print("tushare is not installed; falling back to local CSV data.")
            return super().load_price_data(split=split)

        _ = ts.pro_api(self.token)
        print("Tushare provider is configured, but this pipeline uses local train/test CSV snapshots by default.")
        return super().load_price_data(split=split)


def get_data_provider(name: str = "baostock", data_path: str = "./data") -> DataProvider:
    normalized = (name or "baostock").lower()
    if normalized in {"local", "csv"}:
        return LocalCsvProvider(data_path=data_path)
    if normalized == "tushare":
        return TushareProvider(data_path=data_path)
    if normalized == "baostock":
        return BaostockProvider(data_path=data_path)
    raise ValueError(f"unsupported data provider: {name}")
