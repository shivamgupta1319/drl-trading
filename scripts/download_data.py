#!/usr/bin/env python3
"""
CLI script to download historical 5-minute OHLCV data for all tickers,
compute technical indicators, and save to parquet + SQLite.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --tickers RELIANCE.NS TCS.NS
    python scripts/download_data.py --interval 1h
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import TICKERS, DATA_INTERVAL
from src.data.fetcher import fetch_all_historical, load_cached_data
from src.data.indicators import compute_indicators
from src.data.store import save_ohlcv, init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("download_data")


def main():
    parser = argparse.ArgumentParser(description="Download historical market data")
    parser.add_argument(
        "--tickers", nargs="+", default=TICKERS,
        help="Ticker symbols to download (default: all configured tickers)",
    )
    parser.add_argument(
        "--interval", default=DATA_INTERVAL,
        help=f"Candle interval (default: {DATA_INTERVAL})",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Force re-download even if cache exists",
    )
    parser.add_argument(
        "--no-db", action="store_true",
        help="Skip saving to SQLite database",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("DRL Trading — Data Download Pipeline")
    logger.info(f"Tickers: {args.tickers}")
    logger.info(f"Interval: {args.interval}")
    logger.info("=" * 60)

    # Initialize database
    if not args.no_db:
        init_db()

    # Download data
    logger.info("\n📥 Step 1: Downloading OHLCV data...")
    all_data = fetch_all_historical(
        tickers=args.tickers,
        interval=args.interval,
        save=True,
    )

    if not all_data:
        logger.error("No data downloaded. Exiting.")
        sys.exit(1)

    # Compute indicators
    logger.info("\n📊 Step 2: Computing technical indicators...")
    for ticker, df in all_data.items():
        logger.info(f"\n  Processing {ticker} ({len(df)} bars)...")
        df_with_indicators = compute_indicators(df)
        all_data[ticker] = df_with_indicators

        # Save enriched data to parquet
        safe_name = ticker.replace(".", "_")
        from config.settings import PROCESSED_DATA_DIR
        path = PROCESSED_DATA_DIR / f"{safe_name}_{args.interval}_features.parquet"
        df_with_indicators.to_parquet(path)
        logger.info(f"  Saved features → {path}")

    # Save to database
    if not args.no_db:
        logger.info("\n💾 Step 3: Saving to SQLite...")
        for ticker, df in all_data.items():
            save_ohlcv(df, ticker)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("✅ Download complete!")
    for ticker, df in all_data.items():
        logger.info(
            f"  {ticker}: {len(df)} bars | "
            f"{df.index.min()} → {df.index.max()}"
        )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
