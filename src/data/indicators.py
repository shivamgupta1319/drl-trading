"""
Technical indicator computation using pandas-ta-classic.
Computes momentum, trend, volatility, and volume indicators
on OHLCV data and returns a feature-enriched DataFrame.
"""

import logging

import pandas as pd

try:
    import pandas_ta_classic as ta
except ImportError:
    raise ImportError(
        "pandas-ta-classic is required. Install with: pip install pandas-ta-classic"
    )

from config.settings import INDICATOR_CONFIG, INDICATOR_COLUMNS

logger = logging.getLogger(__name__)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all technical indicators on an OHLCV DataFrame.

    Expects columns: open, high, low, close, volume
    Returns the same DataFrame with indicator columns appended.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.

    Returns:
        DataFrame with original + indicator columns.
    """
    df = df.copy()

    # Validate required columns
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info(f"Computing indicators on {len(df)} bars...")

    # ── Momentum ──────────────────────────────────
    # RSI
    rsi = ta.rsi(df["close"], length=INDICATOR_CONFIG["rsi_period"])
    if rsi is not None:
        df["rsi_14"] = rsi

    # Stochastic RSI
    stochrsi = ta.stochrsi(df["close"], length=INDICATOR_CONFIG["stochrsi_period"])
    if stochrsi is not None and not stochrsi.empty:
        # stochrsi returns multiple columns; use %K
        stochrsi_cols = stochrsi.columns
        df["stochrsi_14"] = stochrsi[stochrsi_cols[0]]

    # ── Trend ─────────────────────────────────────
    # MACD
    macd = ta.macd(
        df["close"],
        fast=INDICATOR_CONFIG["macd_fast"],
        slow=INDICATOR_CONFIG["macd_slow"],
        signal=INDICATOR_CONFIG["macd_signal"],
    )
    if macd is not None and not macd.empty:
        macd_cols = macd.columns.tolist()
        df["macd"] = macd[macd_cols[0]]           # MACD line
        df["macd_hist"] = macd[macd_cols[1]]       # Histogram
        df["macd_signal"] = macd[macd_cols[2]]     # Signal line

    # EMAs
    for period in INDICATOR_CONFIG["ema_periods"]:
        ema = ta.ema(df["close"], length=period)
        if ema is not None:
            df[f"ema_{period}"] = ema

    # ADX
    adx = ta.adx(
        df["high"], df["low"], df["close"],
        length=INDICATOR_CONFIG["adx_period"],
    )
    if adx is not None and not adx.empty:
        adx_cols = adx.columns.tolist()
        # First column is typically ADX
        df["adx_14"] = adx[adx_cols[0]]

    # ── Volatility ────────────────────────────────
    # Bollinger Bands
    bbands = ta.bbands(
        df["close"],
        length=INDICATOR_CONFIG["bbands_period"],
        std=INDICATOR_CONFIG["bbands_std"],
    )
    if bbands is not None and not bbands.empty:
        bb_cols = bbands.columns.tolist()
        df["bb_lower"] = bbands[bb_cols[0]]
        df["bb_mid"] = bbands[bb_cols[1]]
        df["bb_upper"] = bbands[bb_cols[2]]

    # ATR
    atr = ta.atr(
        df["high"], df["low"], df["close"],
        length=INDICATOR_CONFIG["atr_period"],
    )
    if atr is not None:
        df["atr_14"] = atr

    # ── Volume ────────────────────────────────────
    # OBV
    obv = ta.obv(df["close"], df["volume"])
    if obv is not None:
        df["obv"] = obv

    # Volume SMA
    vol_sma = ta.sma(df["volume"], length=INDICATOR_CONFIG["volume_sma_period"])
    if vol_sma is not None:
        df["volume_sma_20"] = vol_sma

    # VWAP (requires high, low, close, volume)
    vwap = ta.vwap(df["high"], df["low"], df["close"], df["volume"])
    if vwap is not None:
        df["vwap"] = vwap

    # ── Validate output ───────────────────────────
    computed = [c for c in INDICATOR_COLUMNS if c in df.columns]
    missing_indicators = [c for c in INDICATOR_COLUMNS if c not in df.columns]

    if missing_indicators:
        logger.warning(f"Could not compute indicators: {missing_indicators}")

    logger.info(
        f"Computed {len(computed)}/{len(INDICATOR_COLUMNS)} indicators. "
        f"NaN rows from warmup: {df[computed].isna().any(axis=1).sum()}"
    )

    return df


def get_available_indicators(df: pd.DataFrame) -> list[str]:
    """Return list of indicator columns present in the DataFrame."""
    return [c for c in INDICATOR_COLUMNS if c in df.columns]
