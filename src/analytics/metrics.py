"""
Performance metrics computation from trade history and portfolio data.
"""

import numpy as np
import pandas as pd


def max_drawdown(portfolio_values: np.ndarray | list) -> float:
    """Peak-to-trough maximum drawdown."""
    values = np.array(portfolio_values)
    peak = np.maximum.accumulate(values)
    drawdowns = (peak - values) / peak
    return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0


def sharpe_ratio(
    returns: np.ndarray, risk_free_rate: float = 0.0, periods: int = 252
) -> float:
    """Annualized Sharpe ratio from daily returns."""
    excess = returns - risk_free_rate / periods
    mean_r = np.mean(excess)
    std_r = np.std(excess)
    if std_r < 1e-10:
        return 0.0
    return float(mean_r / std_r * np.sqrt(periods))


def sortino_ratio(
    returns: np.ndarray, risk_free_rate: float = 0.0, periods: int = 252
) -> float:
    """Annualized Sortino ratio (downside deviation only)."""
    excess = returns - risk_free_rate / periods
    downside = excess[excess < 0]
    down_std = np.std(downside) if len(downside) > 0 else 1e-10
    return float(np.mean(excess) / down_std * np.sqrt(periods))


def win_rate(returns: np.ndarray) -> float:
    """Percentage of positive return periods."""
    if len(returns) == 0:
        return 0.0
    return float(np.sum(returns > 0) / len(returns))


def profit_factor(returns: np.ndarray) -> float:
    """Gross profit / gross loss."""
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    return float(gains / losses) if losses > 0 else float("inf")


def avg_win_loss_ratio(returns: np.ndarray) -> float:
    """Average winning trade / average losing trade."""
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    avg_w = np.mean(wins) if len(wins) > 0 else 0.0
    avg_l = abs(np.mean(losses)) if len(losses) > 0 else 1e-10
    return float(avg_w / avg_l)


def calmar_ratio(total_return: float, max_dd: float) -> float:
    """CAGR / Maximum Drawdown."""
    return float(total_return / max_dd) if max_dd > 0 else 0.0


def compute_all_metrics(
    portfolio_values: list | np.ndarray,
    initial_capital: float,
) -> dict[str, float]:
    """
    Compute all performance metrics from a portfolio value series.

    Args:
        portfolio_values: Time series of portfolio values.
        initial_capital: Starting capital.

    Returns:
        Dict of metric name → value.
    """
    values = np.array(portfolio_values)
    if len(values) < 2:
        return {"error": "Insufficient data"}

    # Daily returns
    returns = np.diff(values) / values[:-1]

    final_value = values[-1]
    total_ret = (final_value - initial_capital) / initial_capital
    max_dd = max_drawdown(values)

    return {
        "initial_capital": float(initial_capital),
        "final_value": float(final_value),
        "total_return": float(total_ret),
        "total_return_pct": float(total_ret * 100),
        "sharpe_ratio": sharpe_ratio(returns),
        "sortino_ratio": sortino_ratio(returns),
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd * 100,
        "win_rate": win_rate(returns),
        "win_rate_pct": win_rate(returns) * 100,
        "profit_factor": profit_factor(returns),
        "avg_win_loss_ratio": avg_win_loss_ratio(returns),
        "calmar_ratio": calmar_ratio(total_ret, max_dd),
        "total_trades": len(returns),
        "winning_periods": int(np.sum(returns > 0)),
        "losing_periods": int(np.sum(returns < 0)),
    }
