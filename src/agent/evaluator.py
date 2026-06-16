"""
Backtesting and evaluation: run trained models on test data,
compute metrics, and compare against benchmarks.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.env.trading_env import TradingEnv
from src.agent.trainer import make_env, ALGO_CLASSES

logger = logging.getLogger(__name__)


def backtest(
    model,
    test_data: dict[str, np.ndarray],
    test_prices: dict[str, np.ndarray],
    test_days: list[list[int]],
    vecnorm_path: str | None = None,
    initial_capital: float = 100_000.0,
    deterministic: bool = True,
) -> dict[str, Any]:
    """
    Run a trained model on test data and collect results.

    Args:
        model: Trained SB3 model.
        test_data: Test indicator data per ticker.
        test_prices: Test price data per ticker.
        test_days: Test day indices.
        vecnorm_path: Path to VecNormalize stats.
        initial_capital: Starting capital.
        deterministic: Use deterministic actions (no exploration).

    Returns:
        Dict with portfolio values, trades, and per-day metrics.
    """
    # Create test environment
    env = DummyVecEnv([
        make_env(test_data, test_prices, test_days, initial_capital)
    ])

    if vecnorm_path:
        env = VecNormalize.load(vecnorm_path, env)
        env.training = False
        env.norm_reward = False

    all_portfolio_values = []
    all_daily_returns = []
    all_trades = []
    episode_rewards = []

    # Run through all test days
    num_episodes = len(test_days)
    logger.info(f"Backtesting on {num_episodes} trading days...")

    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        episode_values = [initial_capital]
        episode_reward = 0.0
        step = 0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, dones, infos = env.step(action)
            done = dones[0]
            info = infos[0]

            episode_reward += reward[0]
            if "portfolio_value" in info:
                episode_values.append(info["portfolio_value"])

            step += 1

        # Collect episode results
        all_portfolio_values.extend(episode_values)
        episode_rewards.append(episode_reward)

        start_val = episode_values[0]
        end_val = episode_values[-1]
        daily_return = (end_val - start_val) / start_val
        all_daily_returns.append(daily_return)

        if (ep + 1) % 10 == 0:
            logger.info(
                f"  Day {ep+1}/{num_episodes}: "
                f"₹{start_val:,.0f} → ₹{end_val:,.0f} "
                f"({daily_return:+.2%})"
            )

    # Compute aggregate metrics
    returns = np.array(all_daily_returns)
    portfolio_values = np.array(all_portfolio_values)

    metrics = compute_backtest_metrics(returns, portfolio_values, initial_capital)
    metrics["num_episodes"] = num_episodes
    metrics["mean_episode_reward"] = float(np.mean(episode_rewards))

    logger.info(f"\nBacktest Results:")
    for k, v in metrics.items():
        if isinstance(v, float):
            logger.info(f"  {k}: {v:.4f}")
        else:
            logger.info(f"  {k}: {v}")

    return {
        "metrics": metrics,
        "portfolio_values": all_portfolio_values,
        "daily_returns": all_daily_returns,
        "episode_rewards": episode_rewards,
    }


def compute_backtest_metrics(
    daily_returns: np.ndarray,
    portfolio_values: np.ndarray,
    initial_capital: float,
) -> dict[str, float]:
    """Compute comprehensive performance metrics from backtest results."""
    # Total return
    final_value = portfolio_values[-1]
    total_return = (final_value - initial_capital) / initial_capital

    # Sharpe Ratio (annualized from daily returns)
    mean_daily = np.mean(daily_returns)
    std_daily = np.std(daily_returns)
    sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0

    # Sortino Ratio (using downside deviation)
    downside = daily_returns[daily_returns < 0]
    downside_std = np.std(downside) if len(downside) > 0 else 1e-10
    sortino = (mean_daily / downside_std * np.sqrt(252)) if downside_std > 0 else 0.0

    # Maximum Drawdown
    peak = np.maximum.accumulate(portfolio_values)
    drawdowns = (peak - portfolio_values) / peak
    max_drawdown = float(np.max(drawdowns))

    # Win Rate
    winning_days = np.sum(daily_returns > 0)
    total_days = len(daily_returns)
    win_rate = winning_days / total_days if total_days > 0 else 0.0

    # Profit Factor
    gains = daily_returns[daily_returns > 0].sum()
    losses = abs(daily_returns[daily_returns < 0].sum())
    profit_factor = gains / losses if losses > 0 else float("inf")

    # Average Win / Average Loss
    avg_win = np.mean(daily_returns[daily_returns > 0]) if winning_days > 0 else 0.0
    avg_loss = np.mean(daily_returns[daily_returns < 0]) if len(downside) > 0 else 0.0
    risk_reward = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

    # Calmar Ratio
    calmar = total_return / max_drawdown if max_drawdown > 0 else 0.0

    return {
        "total_return": float(total_return),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "max_drawdown": float(max_drawdown),
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "risk_reward_ratio": float(risk_reward),
        "calmar_ratio": float(calmar),
        "mean_daily_return": float(mean_daily),
        "std_daily_return": float(std_daily),
        "final_value": float(final_value),
    }


def buy_and_hold_benchmark(
    prices: dict[str, np.ndarray],
    trading_days: list[list[int]],
    initial_capital: float = 100_000.0,
) -> dict[str, float]:
    """
    Compute buy-and-hold benchmark: equal-weight portfolio
    across all stocks, bought at start of test period.

    Returns metrics dict for comparison.
    """
    tickers = list(prices.keys())
    allocation = initial_capital / len(tickers)

    # Buy at first bar of first day
    first_bar = trading_days[0][0]
    shares = {}
    for ticker in tickers:
        price = prices[ticker][first_bar]
        shares[ticker] = allocation / price

    # Track portfolio value across all days
    portfolio_values = []
    daily_returns = []

    for day_indices in trading_days:
        start_val = sum(
            shares[t] * prices[t][day_indices[0]] for t in tickers
        )
        end_val = sum(
            shares[t] * prices[t][day_indices[-1]] for t in tickers
        )
        portfolio_values.extend([
            sum(shares[t] * prices[t][idx] for t in tickers)
            for idx in day_indices
        ])
        daily_returns.append((end_val - start_val) / start_val if start_val > 0 else 0)

    metrics = compute_backtest_metrics(
        np.array(daily_returns),
        np.array(portfolio_values),
        initial_capital,
    )
    logger.info(f"\nBuy-and-Hold Benchmark:")
    for k, v in metrics.items():
        if isinstance(v, float):
            logger.info(f"  {k}: {v:.4f}")

    return metrics
