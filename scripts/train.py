#!/usr/bin/env python3
"""
CLI script to train a DRL agent on historical data.

Usage:
    python scripts/train.py
    python scripts/train.py --algo ppo --timesteps 500000
    python scripts/train.py --algo sac --timesteps 1000000 --name my_run
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    TICKERS, DATA_INTERVAL, INDICATOR_COLUMNS,
    PROCESSED_DATA_DIR, DEFAULT_TOTAL_TIMESTEPS, INITIAL_CAPITAL,
)
from src.data.preprocessor import (
    FeatureNormalizer, drop_warmup_rows, split_by_time, split_into_trading_days,
)
from src.agent.trainer import train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def load_and_prepare_data(tickers: list[str], interval: str):
    """Load processed data, split into train/val/test, prepare for env."""
    all_frames = {}

    for ticker in tickers:
        safe_name = ticker.replace(".", "_")
        path = PROCESSED_DATA_DIR / f"{safe_name}_{interval}_features.parquet"
        if not path.exists():
            logger.error(f"Data not found: {path}. Run download_data.py first.")
            sys.exit(1)
        all_frames[ticker] = pd.read_parquet(path)
        logger.info(f"Loaded {ticker}: {len(all_frames[ticker])} bars")

    # Use the first ticker's index as reference for aligned splitting
    ref_ticker = tickers[0]
    ref_df = all_frames[ref_ticker]

    # Drop warmup rows across all tickers (aligned)
    min_start = max(
        drop_warmup_rows(df).index.min()
        for df in all_frames.values()
    )
    for ticker in tickers:
        all_frames[ticker] = all_frames[ticker][all_frames[ticker].index >= min_start]

    # Find common date range
    common_dates = None
    for ticker in tickers:
        dates = set(all_frames[ticker].index.date)
        common_dates = dates if common_dates is None else common_dates & dates

    logger.info(f"Common trading days: {len(common_dates)}")

    # Split by time (use reference ticker for split points)
    ref_clean = all_frames[ref_ticker]
    train_df, val_df, test_df = split_by_time(ref_clean)

    train_dates = set(train_df.index.date)
    val_dates = set(val_df.index.date)
    test_dates = set(test_df.index.date)

    # Prepare numpy arrays for the environment
    indicator_cols = [c for c in INDICATOR_COLUMNS if c in ref_clean.columns]

    def prepare_split(date_set):
        data = {}
        prices = {}
        all_indices = []

        for ticker in tickers:
            df = all_frames[ticker]
            mask = df.index.map(lambda x: x.date() in date_set)
            split_df = df[mask]

            # Extract indicator values as numpy array
            data[ticker] = split_df[indicator_cols].values.astype(np.float32)
            prices[ticker] = split_df["close"].values.astype(np.float32)

        # Build trading day index lists
        ref_split = all_frames[ref_ticker]
        mask = ref_split.index.map(lambda x: x.date() in date_set)
        split_ref = ref_split[mask]

        day_groups = split_ref.groupby(split_ref.index.date)
        trading_days = []
        offset = 0
        for date, group in day_groups:
            n = len(group)
            if n >= 10:
                trading_days.append(list(range(offset, offset + n)))
            offset += n

        return data, prices, trading_days

    logger.info("Preparing train split...")
    train_data, train_prices, train_days = prepare_split(train_dates)
    logger.info(f"  Training days: {len(train_days)}")

    logger.info("Preparing validation split...")
    val_data, val_prices, val_days = prepare_split(val_dates)
    logger.info(f"  Validation days: {len(val_days)}")

    logger.info("Preparing test split...")
    test_data, test_prices, test_days = prepare_split(test_dates)
    logger.info(f"  Test days: {len(test_days)}")

    return (
        train_data, train_prices, train_days,
        val_data, val_prices, val_days,
        test_data, test_prices, test_days,
    )


def main():
    parser = argparse.ArgumentParser(description="Train DRL trading agent")
    parser.add_argument("--algo", default="ppo", choices=["ppo", "a2c", "sac"])
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS)
    parser.add_argument("--name", type=str, default=None, help="Run name")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("DRL Trading — Agent Training")
    logger.info(f"Algorithm: {args.algo.upper()}")
    logger.info(f"Timesteps: {args.timesteps:,}")
    logger.info("=" * 60)

    # Load and prepare data
    (
        train_data, train_prices, train_days,
        val_data, val_prices, val_days,
        test_data, test_prices, test_days,
    ) = load_and_prepare_data(TICKERS, DATA_INTERVAL)

    # Train
    model, model_path, vecnorm_path = train(
        algo_name=args.algo,
        train_data=train_data,
        train_prices=train_prices,
        train_days=train_days,
        val_data=val_data,
        val_prices=val_prices,
        val_days=val_days,
        total_timesteps=args.timesteps,
        initial_capital=args.capital,
        run_name=args.name,
    )

    logger.info("\n" + "=" * 60)
    logger.info("✅ Training complete!")
    logger.info(f"Model: {model_path}")
    logger.info(f"Normalizer: {vecnorm_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
