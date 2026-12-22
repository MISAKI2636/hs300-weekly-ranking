from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd


class DailyCrossSectionalZScoreScaler:
    """Date-wise cross-sectional z-score normalizer for Transformer features."""

    def __init__(self, date_col: str = "\u65e5\u671f", eps: float = 1e-8):
        self.date_col = date_col
        self.eps = eps
        self.feature_names_: List[str] | None = None
        self.method = "daily_cross_sectional_zscore"

    def fit(self, frame: pd.DataFrame, features: Sequence[str] | None = None):
        self.feature_names_ = self._resolve_features(frame, features)
        return self

    def transform(self, frame: pd.DataFrame, features: Sequence[str] | None = None) -> pd.DataFrame:
        feature_list = self._resolve_features(frame, features)
        out = frame.copy()
        out.loc[:, feature_list] = out.loc[:, feature_list].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        if self.date_col in out.columns:
            out.loc[:, feature_list] = out.groupby(self.date_col, sort=False)[feature_list].transform(self._zscore)
        else:
            out.loc[:, feature_list] = self._zscore(out.loc[:, feature_list])

        out.loc[:, feature_list] = out.loc[:, feature_list].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out if self.date_col in frame.columns else out.loc[:, feature_list]

    def fit_transform(self, frame: pd.DataFrame, features: Sequence[str] | None = None) -> pd.DataFrame:
        return self.fit(frame, features).transform(frame, features)

    def _resolve_features(self, frame: pd.DataFrame, features: Sequence[str] | None) -> List[str]:
        if features is not None:
            return list(features)
        if self.feature_names_ is not None:
            return list(self.feature_names_)
        return [col for col in frame.columns if col != self.date_col]

    def _zscore(self, values: pd.DataFrame) -> pd.DataFrame:
        return (values - values.mean()) / (values.std() + self.eps)


def apply_daily_cross_sectional_zscore(
    frame: pd.DataFrame,
    features: Sequence[str],
    date_col: str = "\u65e5\u671f",
    eps: float = 1e-8,
) -> pd.DataFrame:
    scaler = DailyCrossSectionalZScoreScaler(date_col=date_col, eps=eps)
    return scaler.fit_transform(frame, features)


def transform_with_saved_scaler(scaler, frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    feature_list = list(features)
    if getattr(scaler, "method", None) == "daily_cross_sectional_zscore":
        return scaler.transform(frame, feature_list)

    out = frame.copy()
    out.loc[:, feature_list] = scaler.transform(out.loc[:, feature_list])
    return out
