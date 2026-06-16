"""
Report generator: produces markdown performance reports
from trade history and metrics.
"""

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import PROJECT_ROOT
from src.analytics.metrics import compute_all_metrics
from src.data.store import load_trades, load_daily_pnl

logger = logging.getLogger(__name__)


def generate_report(
    session: str | None = None,
    portfolio_values: list | None = None,
    initial_capital: float = 100_000.0,
    backtest_metrics: dict | None = None,
    output_path: str | None = None,
) -> str:
    """
    Generate a comprehensive markdown performance report.

    Args:
        session: Trading session ID to load trades from.
        portfolio_values: Portfolio value time series.
        initial_capital: Starting capital.
        backtest_metrics: Optional backtest results for overfitting comparison.
        output_path: Optional file path to save the report.

    Returns:
        Report content as markdown string.
    """
    # Load trade data
    trades_df = load_trades(session)
    daily_pnl_df = load_daily_pnl(session)

    # Compute metrics
    metrics = {}
    if portfolio_values:
        metrics = compute_all_metrics(portfolio_values, initial_capital)

    report = []
    report.append("# DRL Trading System — Performance Report")
    report.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}")
    if session:
        report.append(f"**Session:** {session}")
    report.append("")

    # Summary metrics
    if metrics:
        report.append("## 📊 Performance Summary\n")
        report.append("| Metric | Value |")
        report.append("|--------|-------|")
        report.append(f"| Initial Capital | ₹{metrics.get('initial_capital', initial_capital):,.2f} |")
        report.append(f"| Final Value | ₹{metrics.get('final_value', 0):,.2f} |")
        report.append(f"| Total Return | {metrics.get('total_return_pct', 0):.2f}% |")
        report.append(f"| Sharpe Ratio | {metrics.get('sharpe_ratio', 0):.3f} |")
        report.append(f"| Sortino Ratio | {metrics.get('sortino_ratio', 0):.3f} |")
        report.append(f"| Max Drawdown | {metrics.get('max_drawdown_pct', 0):.2f}% |")
        report.append(f"| Win Rate | {metrics.get('win_rate_pct', 0):.1f}% |")
        report.append(f"| Profit Factor | {metrics.get('profit_factor', 0):.2f} |")
        report.append(f"| Risk/Reward | {metrics.get('avg_win_loss_ratio', 0):.2f} |")
        report.append(f"| Calmar Ratio | {metrics.get('calmar_ratio', 0):.3f} |")
        report.append(f"| Total Trades | {metrics.get('total_trades', 0)} |")
        report.append("")

    # Trade summary
    if not trades_df.empty:
        report.append("## 🔄 Trade Summary\n")
        report.append(f"- **Total Trades:** {len(trades_df)}")
        report.append(f"- **Buy Trades:** {len(trades_df[trades_df['side'] == 'BUY'])}")
        report.append(f"- **Sell Trades:** {len(trades_df[trades_df['side'] == 'SELL'])}")
        report.append(f"- **Total Fees Paid:** ₹{trades_df['fees'].sum():,.2f}")
        report.append("")

        # Per-stock breakdown
        report.append("### Per-Stock Activity\n")
        report.append("| Stock | Buys | Sells | Total Fees |")
        report.append("|-------|------|-------|------------|")
        for ticker, group in trades_df.groupby("ticker"):
            buys = len(group[group["side"] == "BUY"])
            sells = len(group[group["side"] == "SELL"])
            fees = group["fees"].sum()
            report.append(f"| {ticker} | {buys} | {sells} | ₹{fees:,.2f} |")
        report.append("")

    # Daily P&L
    if not daily_pnl_df.empty:
        report.append("## 📅 Daily P&L\n")
        report.append("| Date | Start | End | Return | Trades |")
        report.append("|------|-------|-----|--------|--------|")
        for _, row in daily_pnl_df.iterrows():
            ret = 0
            if row["starting_value"] > 0:
                ret = ((row["ending_value"] - row["starting_value"]) / row["starting_value"]) * 100
            emoji = "🟢" if ret >= 0 else "🔴"
            report.append(
                f"| {row['date']} | ₹{row['starting_value']:,.0f} | "
                f"₹{row['ending_value']:,.0f} | {emoji} {ret:+.2f}% | "
                f"{row['total_trades']} |"
            )
        report.append("")

    # Overfitting check
    if backtest_metrics and metrics:
        report.append("## 🔍 Overfitting Analysis\n")
        report.append("| Metric | Backtest | Paper Trading | Delta |")
        report.append("|--------|----------|---------------|-------|")
        for key in ["total_return", "sharpe_ratio", "max_drawdown", "win_rate"]:
            bt_val = backtest_metrics.get(key, 0)
            pt_val = metrics.get(key, 0)
            delta = pt_val - bt_val
            report.append(f"| {key} | {bt_val:.4f} | {pt_val:.4f} | {delta:+.4f} |")

        bt_sharpe = backtest_metrics.get("sharpe_ratio", 0)
        pt_sharpe = metrics.get("sharpe_ratio", 0)
        if bt_sharpe > 0 and pt_sharpe < bt_sharpe * 0.5:
            report.append("\n> ⚠️ **Overfitting Warning:** Paper trading Sharpe is less than "
                          "50% of backtest Sharpe. Consider increasing dropout or adjusting "
                          "the reward function.")
        report.append("")

    content = "\n".join(report)

    # Save report
    if output_path is None:
        output_path = PROJECT_ROOT / "reports"
        output_path.mkdir(exist_ok=True)
        output_path = output_path / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

    Path(output_path).write_text(content)
    logger.info(f"Report saved → {output_path}")

    return content
