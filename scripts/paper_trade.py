#!/usr/bin/env python3
"""
CLI entry point for live paper trading.

Usage:
    python scripts/paper_trade.py --model models/ppo_20260616/ppo_final
    python scripts/paper_trade.py --model models/ppo_20260616/ppo_final --algo ppo
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import TICKERS, INITIAL_CAPITAL, MODELS_DIR
from src.agent.trainer import load_model, make_env
from src.live.trading_loop import LiveTradingLoop
from src.live.scheduler import run_scheduled_loop

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("paper_trade")


def main():
    parser = argparse.ArgumentParser(description="Run live paper trading")
    parser.add_argument("--model", required=True, help="Path to saved model")
    parser.add_argument("--algo", default="ppo", choices=["ppo", "a2c", "sac"])
    parser.add_argument("--vecnorm", default=None, help="Path to VecNormalize stats")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("DRL Trading — Live Paper Trading")
    logger.info(f"Model: {args.model}")
    logger.info(f"Algorithm: {args.algo.upper()}")
    logger.info(f"Capital: ₹{args.capital:,.2f}")
    logger.info("=" * 60)

    # Load model
    model, _ = load_model(args.algo, args.model, args.vecnorm)

    # Placeholder price bounds (in production, load from normalizer)
    price_bounds = {ticker: (0.0, 10000.0) for ticker in TICKERS}

    # Create trading loop
    loop = LiveTradingLoop(
        model=model,
        normalizer=None,  # Will use default normalization
        price_bounds=price_bounds,
        initial_capital=args.capital,
    )

    # Run scheduled loop
    logger.info("\n🚀 Starting paper trading loop...")
    logger.info("Press Ctrl+C to stop.\n")

    try:
        run_scheduled_loop(
            trading_func=loop.tick,
            warmup_func=loop.warmup,
            teardown_func=loop.teardown,
        )
    except KeyboardInterrupt:
        logger.info("\n⏹️ Paper trading stopped by user.")
        loop.teardown()


if __name__ == "__main__":
    main()
