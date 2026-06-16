"""
Data fetcher: downloads historical OHLCV data from yfinance
and provides live price queries for NSE stocks.
"""

import time
import logging
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from config.settings import (
    TICKERS,
    DATA_INTERVAL,
    DATA_LOOKBACK_DAYS,
    RAW_DATA_DIR,
)

logger = logging.getLogger(__name__)

# Rate limiting: minimum seconds between yfinance requests
_MIN_REQUEST_INTERVAL = 1.0
_last_request_time = 0.0


def _rate_limit() -> None:
    """Enforce minimum interval between API calls."""
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < _MIN_REQUEST_INTERVAL:
        time.sleep(_MIN_REQUEST_INTERVAL - elapsed)
    _last_request_time = time.time()


def fetch_historical(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    interval: str = DATA_INTERVAL,
) -> pd.DataFrame:
    """
    Download historical OHLCV data for a single ticker.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g. "RELIANCE.NS")
        start: Start date string (YYYY-MM-DD). Defaults to DATA_LOOKBACK_DAYS ago.
        end: End date string (YYYY-MM-DD). Defaults to today.
        interval: Candle interval (e.g. "5m", "1h", "1d").

    Returns:
        DataFrame with columns: open, high, low, close, volume
    """
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    if start is None:
        start = (datetime.now() - timedelta(days=DATA_LOOKBACK_DAYS)).strftime(
            "%Y-%m-%d"
        )

    logger.info(f"Fetching {ticker} | {interval} | {start} → {end}")
    _rate_limit()

    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as e:
        logger.error(f"Failed to fetch {ticker}: {e}")
        raise

    if df.empty:
        logger.warning(f"No data returned for {ticker}")
        return pd.DataFrame()

    # Flatten MultiIndex columns if present (yfinance sometimes returns them)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    # Standardize column names to lowercase
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    # Ensure we have the expected columns
    expected = ["open", "high", "low", "close", "volume"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        logger.warning(f"Missing columns for {ticker}: {missing}")

    # Add ticker column for multi-stock storage
    df["ticker"] = ticker

    # Ensure index is DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df.index.name = "datetime"

    # Drop any rows with NaN in OHLCV
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])

    logger.info(f"Fetched {len(df)} rows for {ticker}")
    return df


def fetch_all_historical(
    tickers: list[str] | None = None,
    interval: str = DATA_INTERVAL,
    save: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Download historical data for all tickers in the universe.

    Args:
        tickers: List of ticker symbols. Defaults to TICKERS from config.
        interval: Candle interval.
        save: If True, save each ticker's data as a parquet file.

    Returns:
        Dictionary mapping ticker → DataFrame.
    """
    if tickers is None:
        tickers = TICKERS

    all_data: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        try:
            df = fetch_historical(ticker, interval=interval)
            if not df.empty:
                all_data[ticker] = df

                if save:
                    # Save to parquet for fast reload
                    safe_name = ticker.replace(".", "_")
                    path = RAW_DATA_DIR / f"{safe_name}_{interval}.parquet"
                    df.to_parquet(path)
                    logger.info(f"Saved {ticker} → {path}")
        except Exception as e:
            logger.error(f"Skipping {ticker}: {e}")
            continue

    logger.info(f"Fetched data for {len(all_data)}/{len(tickers)} tickers")
    return all_data


def load_cached_data(
    ticker: str, interval: str = DATA_INTERVAL
) -> pd.DataFrame | None:
    """
    Load previously downloaded data from parquet cache.

    Returns:
        DataFrame if cache exists, None otherwise.
    """
    safe_name = ticker.replace(".", "_")
    path = RAW_DATA_DIR / f"{safe_name}_{interval}.parquet"

    if path.exists():
        logger.info(f"Loading cached data: {path}")
        df = pd.read_parquet(path)
        return df

    logger.info(f"No cache found for {ticker} at {path}")
    return None


def fetch_live_price(ticker: str) -> dict:
    """
    Get the latest available price for a ticker.

    Note: yfinance has ~15 min delay. For tighter quotes during
    live trading, supplement with nselib.

    Returns:
        Dict with keys: price, volume, timestamp
    """
    _rate_limit()

    try:
        t = yf.Ticker(ticker)
        info = t.fast_info
        return {
            "ticker": ticker,
            "price": float(info.last_price),
            "previous_close": float(info.previous_close),
            "volume": int(info.last_volume) if info.last_volume else 0,
            "timestamp": datetime.now(),
        }
    except Exception as e:
        logger.error(f"Failed to get live price for {ticker}: {e}")
        raise


def fetch_live_prices(tickers: list[str] | None = None) -> list[dict]:
    """
    Get latest prices for all tickers in the universe.

    Returns:
        List of price dicts.
    """
    if tickers is None:
        tickers = TICKERS

    prices = []
    for ticker in tickers:
        try:
            prices.append(fetch_live_price(ticker))
        except Exception as e:
            logger.error(f"Skipping live price for {ticker}: {e}")
    return prices
