#!/usr/bin/env python3
"""
CLI script to evaluate a trained DRL agent on test data.

Usage:
    python scripts/evaluate.py --agent-dir models/ppo_20260616_063749
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO, A2C, SAC

from config.settings import TICKERS, DATA_INTERVAL, INITIAL_CAPITAL
from scripts.train import load_and_prepare_data
from src.agent.evaluator import backtest, buy_and_hold_benchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate")


def load_model(agent_dir: Path):
    """Load the best or final model from the agent directory."""
    if (agent_dir / "best_model.zip").exists():
        model_path = agent_dir / "best_model.zip"
    elif (agent_dir / "ppo_final.zip").exists():
        model_path = agent_dir / "ppo_final.zip"
    elif (agent_dir / "a2c_final.zip").exists():
        model_path = agent_dir / "a2c_final.zip"
    elif (agent_dir / "sac_final.zip").exists():
        model_path = agent_dir / "sac_final.zip"
    else:
        # Fallback to any .zip file
        zips = list(agent_dir.glob("*.zip"))
        if not zips:
            raise FileNotFoundError(f"No model .zip found in {agent_dir}")
        model_path = zips[0]

    logger.info(f"Loading model: {model_path.name}")
    
    # Try loading with PPO first (most common), then others
    try:
        model = PPO.load(model_path)
        logger.info("Loaded as PPO")
    except Exception:
        try:
            model = A2C.load(model_path)
            logger.info("Loaded as A2C")
        except Exception:
            model = SAC.load(model_path)
            logger.info("Loaded as SAC")
            
    return model


def main():
    parser = argparse.ArgumentParser(description="Evaluate DRL trading agent")
    parser.add_argument("--agent-dir", type=str, required=True, help="Path to the directory containing the model .zip and vec_normalize.pkl")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL)
    args = parser.parse_args()

    agent_dir = Path(args.agent_dir)
    if not agent_dir.exists():
        logger.error(f"Agent directory not found: {agent_dir}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("DRL Trading — Agent Evaluation")
    logger.info("=" * 60)

    # 1. Load data
    logger.info("Loading test data split...")
    (
        train_data, train_prices, train_days,
        val_data, val_prices, val_days,
        test_data, test_prices, test_days,
    ) = load_and_prepare_data(TICKERS, DATA_INTERVAL)

    # 2. Load model
    model = load_model(agent_dir)

    # 3. Load normalizer (if exists)
    vecnorm_path = agent_dir / "vec_normalize.pkl"
    if not vecnorm_path.exists():
        logger.warning(f"No vec_normalize.pkl found in {agent_dir}. Using raw states.")
        vecnorm_path_str = None
    else:
        logger.info("Loaded observation normalizer")
        vecnorm_path_str = str(vecnorm_path)

    # 4. Evaluate Agent
    logger.info("\n--- Agent Performance ---")
    results = backtest(
        model=model,
        test_data=test_data,
        test_prices=test_prices,
        test_days=test_days,
        vecnorm_path=vecnorm_path_str,
        initial_capital=args.capital,
        deterministic=True
    )
    
    # 5. Evaluate Benchmark
    logger.info("\n--- Benchmark (Buy & Hold) ---")
    benchmark_metrics = buy_and_hold_benchmark(
        prices=test_prices,
        trading_days=test_days,
        initial_capital=args.capital
    )
    
    # 6. Generate Markdown Report
    report = []
    report.append(f"# DRL Trading System — Evaluation Report")
    report.append(f"**Agent:** {agent_dir.name}")
    report.append("")
    report.append("### 🔍 Evaluation vs Benchmark")
    report.append("")
    report.append("| Metric | AI Agent | Buy & Hold |")
    report.append("| :--- | :--- | :--- |")
    
    agent_metrics = results["metrics"]
    metrics_to_show = {
        "Total Return": ("total_return", True),
        "Win Rate": ("win_rate", True),
        "Sharpe Ratio": ("sharpe_ratio", False),
        "Max Drawdown": ("max_drawdown", True),
        "Profit Factor": ("profit_factor", False)
    }
    
    for name, (key, is_pct) in metrics_to_show.items():
        ag_val = agent_metrics.get(key, 0)
        bm_val = benchmark_metrics.get(key, 0)
        if is_pct:
            report.append(f"| **{name}** | {ag_val*100:+.2f}% | {bm_val*100:+.2f}% |")
        else:
            report.append(f"| **{name}** | {ag_val:.2f} | {bm_val:.2f} |")
    
    report_content = "\n".join(report)
    
    import datetime
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    report_file = reports_dir / f"eval_{agent_dir.name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_file.write_text(report_content)
    
    logger.info(f"\nEvaluation complete! Report saved to {report_file}")
    logger.info("If the Agent Performance is significantly better than the Benchmark, you can deploy it to Paper Trading.")

if __name__ == "__main__":
    main()
