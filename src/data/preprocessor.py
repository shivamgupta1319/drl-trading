"""
Data preprocessor: normalization, train/val/test split,
and feature matrix construction for the RL environment.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import (
    INDICATOR_COLUMNS,
    INDICATOR_WARMUP_BARS,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
)

logger = logging.getLogger(__name__)


class FeatureNormalizer:
    """Min-Max normalizer fitted on training data to prevent look-ahead bias."""

    def __init__(self):
        self.min_vals: Optional[pd.Series] = None
        self.max_vals: Optional[pd.Series] = None
        self.columns: Optional[list[str]] = None
        self._fitted = False

    def fit(self, df: pd.DataFrame, columns: list[str] | None = None) -> "FeatureNormalizer":
        if columns is None:
            columns = [c for c in INDICATOR_COLUMNS if c in df.columns]
        self.columns = columns
        self.min_vals = df[columns].min()
        self.max_vals = df[columns].max()
        self._fitted = True
        logger.info(f"Normalizer fitted on {len(columns)} features")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Normalizer must be fitted before transform")
        df = df.copy()
        for col in self.columns:
            if col not in df.columns:
                continue
            range_val = self.max_vals[col] - self.min_vals[col]
            if range_val == 0:
                df[col] = 0.0
            else:
                df[col] = ((df[col] - self.min_vals[col]) / range_val).clip(0.0, 1.0)
        return df

    def fit_transform(self, df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        self.fit(df, columns)
        return self.transform(df)

    def get_params(self) -> dict:
        return {
            "columns": self.columns,
            "min_vals": self.min_vals.to_dict() if self.min_vals is not None else None,
            "max_vals": self.max_vals.to_dict() if self.max_vals is not None else None,
        }


def drop_warmup_rows(df: pd.DataFrame, warmup: int = INDICATOR_WARMUP_BARS) -> pd.DataFrame:
    """Drop initial rows containing NaN from indicator warmup."""
    indicator_cols = [c for c in INDICATOR_COLUMNS if c in df.columns]
    if indicator_cols:
        before = len(df)
        df = df.dropna(subset=indicator_cols)
        logger.info(f"Dropped {before - len(df)} warmup rows")
    return df


def split_by_time(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Time-based split maintaining temporal order (no shuffling)."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df


def split_into_trading_days(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split intraday data into individual trading days (one episode per day)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    days = []
    for date, group in df.groupby(df.index.date):
        if len(group) >= 10:  # Skip days with too few candles
            days.append(group)
    logger.info(f"Split into {len(days)} trading days")
    return days


def prepare_dataset(
    data: dict[str, pd.DataFrame],
    normalizer: FeatureNormalizer | None = None,
) -> tuple[dict[str, pd.DataFrame], FeatureNormalizer]:
    """
    Full preprocessing pipeline:
    1. Drop warmup NaN rows
    2. Fit normalizer on combined data (or use provided one)
    3. Normalize all indicator columns
    """
    processed = {}
    fit_new = normalizer is None
    if fit_new:
        normalizer = FeatureNormalizer()

    for ticker, df in data.items():
        processed[ticker] = drop_warmup_rows(df)

    if fit_new:
        combined = pd.concat(processed.values(), ignore_index=True)
        indicator_cols = [c for c in INDICATOR_COLUMNS if c in combined.columns]
        normalizer.fit(combined, indicator_cols)

    for ticker in processed:
        processed[ticker] = normalizer.transform(processed[ticker])

    return processed, normalizer
