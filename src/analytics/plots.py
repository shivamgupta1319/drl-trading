"""
Visualization module: equity curves, drawdown charts, trade distributions.
"""

import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

PLOTS_DIR = PROJECT_ROOT / "reports" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Style
plt.style.use("dark_background")
COLORS = {
    "primary": "#00D4AA",
    "danger": "#FF6B6B",
    "warning": "#FFD93D",
    "neutral": "#8B95A5",
    "bg": "#0D1117",
    "grid": "#1E2633",
}


def plot_equity_curve(
    portfolio_values: list | np.ndarray,
    benchmark_values: list | np.ndarray | None = None,
    title: str = "Equity Curve",
    save_path: str | None = None,
) -> str:
    """Plot portfolio value over time with optional benchmark."""
    fig, ax = plt.subplots(figsize=(14, 6), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    values = np.array(portfolio_values)
    ax.plot(values, color=COLORS["primary"], linewidth=1.5, label="DRL Agent")

    if benchmark_values is not None:
        bm = np.array(benchmark_values)
        ax.plot(bm, color=COLORS["neutral"], linewidth=1.2,
                linestyle="--", alpha=0.7, label="Buy & Hold")

    ax.set_title(title, fontsize=14, color="white", pad=15)
    ax.set_xlabel("Time Steps", color=COLORS["neutral"])
    ax.set_ylabel("Portfolio Value (₹)", color=COLORS["neutral"])
    ax.legend(facecolor=COLORS["bg"], edgecolor=COLORS["grid"])
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["neutral"])

    if save_path is None:
        save_path = str(PLOTS_DIR / "equity_curve.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    logger.info(f"Saved equity curve → {save_path}")
    return save_path


def plot_drawdown(
    portfolio_values: list | np.ndarray,
    title: str = "Drawdown Chart",
    save_path: str | None = None,
) -> str:
    """Plot drawdown from peak as a filled area chart."""
    fig, ax = plt.subplots(figsize=(14, 4), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    values = np.array(portfolio_values)
    peak = np.maximum.accumulate(values)
    drawdown = (peak - values) / peak * 100

    ax.fill_between(range(len(drawdown)), drawdown, 0,
                     color=COLORS["danger"], alpha=0.4)
    ax.plot(drawdown, color=COLORS["danger"], linewidth=1.0)

    ax.set_title(title, fontsize=14, color="white", pad=15)
    ax.set_xlabel("Time Steps", color=COLORS["neutral"])
    ax.set_ylabel("Drawdown (%)", color=COLORS["neutral"])
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["neutral"])
    ax.invert_yaxis()

    if save_path is None:
        save_path = str(PLOTS_DIR / "drawdown.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    logger.info(f"Saved drawdown chart → {save_path}")
    return save_path


def plot_returns_distribution(
    returns: np.ndarray,
    title: str = "Daily Returns Distribution",
    save_path: str | None = None,
) -> str:
    """Plot histogram of daily returns."""
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    positive = returns[returns >= 0]
    negative = returns[returns < 0]

    bins = np.linspace(returns.min(), returns.max(), 40)
    ax.hist(positive * 100, bins=bins * 100, color=COLORS["primary"],
            alpha=0.7, label="Positive")
    ax.hist(negative * 100, bins=bins * 100, color=COLORS["danger"],
            alpha=0.7, label="Negative")

    ax.axvline(x=np.mean(returns) * 100, color=COLORS["warning"],
               linestyle="--", linewidth=1.5, label=f"Mean: {np.mean(returns)*100:.3f}%")

    ax.set_title(title, fontsize=14, color="white", pad=15)
    ax.set_xlabel("Return (%)", color=COLORS["neutral"])
    ax.set_ylabel("Frequency", color=COLORS["neutral"])
    ax.legend(facecolor=COLORS["bg"], edgecolor=COLORS["grid"])
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["neutral"])

    if save_path is None:
        save_path = str(PLOTS_DIR / "returns_distribution.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    logger.info(f"Saved returns distribution → {save_path}")
    return save_path


def plot_action_distribution(
    actions: np.ndarray,
    ticker_names: list[str] | None = None,
    title: str = "Action Distribution",
    save_path: str | None = None,
) -> str:
    """Plot distribution of agent actions (buy/sell/hold)."""
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    if ticker_names is None:
        ticker_names = [f"Stock {i+1}" for i in range(actions.shape[1])]

    buys = (actions > ACTION_DEAD_ZONE).sum(axis=0)
    sells = (actions < -ACTION_DEAD_ZONE).sum(axis=0)
    holds = actions.shape[0] - buys - sells

    x = np.arange(len(ticker_names))
    width = 0.25

    ax.bar(x - width, buys, width, color=COLORS["primary"], label="Buy")
    ax.bar(x, holds, width, color=COLORS["neutral"], label="Hold")
    ax.bar(x + width, sells, width, color=COLORS["danger"], label="Sell")

    ax.set_title(title, fontsize=14, color="white", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(ticker_names, rotation=45, ha="right")
    ax.set_ylabel("Count", color=COLORS["neutral"])
    ax.legend(facecolor=COLORS["bg"], edgecolor=COLORS["grid"])
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["neutral"])

    if save_path is None:
        save_path = str(PLOTS_DIR / "action_distribution.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    logger.info(f"Saved action distribution → {save_path}")
    return save_path


# Re-export the dead zone constant
from src.env.trading_env import ACTION_DEAD_ZONE
