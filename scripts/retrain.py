#!/usr/bin/env python3
"""
Manual retraining script: fine-tunes the model on recent data.

Usage:
    python scripts/retrain.py --model models/ppo_20260616/ppo_final --algo ppo
    python scripts/retrain.py --model models/ppo_20260616/ppo_final --timesteps 200000
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import TICKERS, DATA_INTERVAL, INITIAL_CAPITAL
from scripts.train import load_and_prepare_data
from src.agent.trainer import load_model, train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("retrain")


def main():
    parser = argparse.ArgumentParser(description="Retrain DRL agent on recent data")
    parser.add_argument("--model", required=True, help="Path to saved model to fine-tune")
    parser.add_argument("--algo", default="ppo", choices=["ppo", "a2c", "sac"])
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--name", default=None, help="Run name for this retraining")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("DRL Trading — Model Retraining (Fine-tune)")
    logger.info(f"Base model: {args.model}")
    logger.info(f"Algorithm: {args.algo.upper()}")
    logger.info(f"Additional timesteps: {args.timesteps:,}")
    logger.info("=" * 60)

    # First, refresh data
    logger.info("\n📥 Step 1: Downloading latest data...")
    from src.data.fetcher import fetch_all_historical
    from src.data.indicators import compute_indicators
    from config.settings import PROCESSED_DATA_DIR

    all_data = fetch_all_historical(save=True)
    for ticker, df in all_data.items():
        df_feat = compute_indicators(df)
        safe_name = ticker.replace(".", "_")
        path = PROCESSED_DATA_DIR / f"{safe_name}_{DATA_INTERVAL}_features.parquet"
        df_feat.to_parquet(path)

    # Prepare data
    logger.info("\n📊 Step 2: Preparing training data...")
    (
        train_data, train_prices, train_days,
        val_data, val_prices, val_days,
        *_,
    ) = load_and_prepare_data(TICKERS, DATA_INTERVAL)

    # Fine-tune
    logger.info("\n🧠 Step 3: Fine-tuning model...")
    run_name = args.name or f"retrain_{args.algo}"
    model, model_path, vecnorm_path = train(
        algo_name=args.algo,
        train_data=train_data,
        train_prices=train_prices,
        train_days=train_days,
        val_data=val_data,
        val_prices=val_prices,
        val_days=val_days,
        total_timesteps=args.timesteps,
        run_name=run_name,
    )

    logger.info("\n" + "=" * 60)
    logger.info("✅ Retraining complete!")
    logger.info(f"Model: {model_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
