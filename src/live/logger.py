"""
Trade and portfolio logger: structured logging to console and SQLite.
"""

import logging
from datetime import datetime

from src.broker.models import Trade
from src.data.store import save_trade, save_daily_pnl

logger = logging.getLogger(__name__)


class TradeLogger:
    """Logs trades and daily P&L to console and SQLite."""

    def __init__(self, session: str | None = None):
        self.session = session or datetime.now().strftime("%Y%m%d_%H%M%S")
        self._daily_start_value: float | None = None
        self._daily_trades = 0
        self._daily_realized_pnl = 0.0

    def start_day(self, portfolio_value: float) -> None:
        """Record starting portfolio value for the day."""
        self._daily_start_value = portfolio_value
        self._daily_trades = 0
        self._daily_realized_pnl = 0.0
        logger.info(f"📈 Day started | Portfolio: ₹{portfolio_value:,.2f}")

    def log_trade(self, trade: Trade, portfolio_value: float, cash: float) -> None:
        """Log a single trade execution."""
        self._daily_trades += 1
        trade_dict = trade.to_dict()
        trade_dict["portfolio_value"] = round(portfolio_value, 2)
        trade_dict["cash_balance"] = round(cash, 2)
        trade_dict["session"] = self.session

        save_trade(trade_dict)

        emoji = "🟢" if trade.side.value == "BUY" else "🔴"
        logger.info(
            f"  {emoji} {trade.side.value} {trade.quantity} {trade.ticker} "
            f"@ ₹{trade.fill_price:,.2f} | "
            f"Fees: ₹{trade.fees:.2f} | "
            f"Portfolio: ₹{portfolio_value:,.2f}"
        )

    def end_day(
        self,
        portfolio_value: float,
        unrealized_pnl: float,
        realized_pnl: float,
    ) -> None:
        """Log end-of-day summary."""
        daily_return = 0.0
        if self._daily_start_value and self._daily_start_value > 0:
            daily_return = (
                (portfolio_value - self._daily_start_value) / self._daily_start_value
            )

        pnl_dict = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "session": self.session,
            "starting_value": self._daily_start_value or portfolio_value,
            "ending_value": portfolio_value,
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "total_trades": self._daily_trades,
        }
        save_daily_pnl(pnl_dict)

        logger.info(
            f"\n📊 Day Summary | "
            f"₹{self._daily_start_value:,.2f} → ₹{portfolio_value:,.2f} | "
            f"Return: {daily_return:+.2%} | "
            f"Trades: {self._daily_trades}"
        )
