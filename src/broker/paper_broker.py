"""
Paper Broker: simulates order execution with realistic Indian market
fees and slippage for intraday trading.
"""

import logging
from datetime import datetime

from config.settings import (
    INITIAL_CAPITAL,
    BROKERAGE_PER_ORDER,
    STT_INTRADAY_RATE,
    SLIPPAGE_RATE,
    EXCHANGE_TXN_RATE,
    SEBI_CHARGES_RATE,
    GST_RATE,
    STAMP_DUTY_RATE,
)
from src.broker.models import Order, Trade, Position, Side

logger = logging.getLogger(__name__)


class PaperBroker:
    """
    Simulates a brokerage account for intraday paper trading.
    
    Handles order execution with realistic fee calculation,
    slippage simulation, and portfolio tracking.
    """

    def __init__(self, initial_capital: float = INITIAL_CAPITAL):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: dict[str, Position] = {}
        self.trade_history: list[Trade] = []
        self.daily_trade_count = 0
        self._realized_pnl = 0.0

    def reset(self) -> None:
        """Reset the broker to initial state."""
        self.cash = self.initial_capital
        self.positions.clear()
        self.trade_history.clear()
        self.daily_trade_count = 0
        self._realized_pnl = 0.0

    def reset_daily(self) -> None:
        """Reset daily counters (called at start of each trading day)."""
        self.daily_trade_count = 0

    # ──────────────────────────────────────────────
    # Fee Calculation
    # ──────────────────────────────────────────────

    def calculate_fees(self, side: Side, quantity: int, price: float) -> dict:
        """
        Calculate all intraday trading fees for an order.

        Returns dict with individual fee components and total.
        """
        trade_value = quantity * price

        brokerage = BROKERAGE_PER_ORDER
        gst = brokerage * GST_RATE

        # STT: intraday is 0.025% on sell side only
        stt = trade_value * STT_INTRADAY_RATE if side == Side.SELL else 0.0

        # Exchange transaction charges: both sides
        exchange_txn = trade_value * EXCHANGE_TXN_RATE

        # SEBI charges: both sides
        sebi = trade_value * SEBI_CHARGES_RATE

        # Stamp duty: buy side only
        stamp_duty = trade_value * STAMP_DUTY_RATE if side == Side.BUY else 0.0

        total = brokerage + gst + stt + exchange_txn + sebi + stamp_duty

        return {
            "brokerage": round(brokerage, 2),
            "gst": round(gst, 2),
            "stt": round(stt, 4),
            "exchange_txn": round(exchange_txn, 4),
            "sebi": round(sebi, 4),
            "stamp_duty": round(stamp_duty, 4),
            "total": round(total, 2),
        }

    def apply_slippage(self, price: float, side: Side) -> float:
        """
        Apply adverse slippage to simulate real market conditions.
        Buys fill slightly higher, sells fill slightly lower.
        """
        if side == Side.BUY:
            return price * (1 + SLIPPAGE_RATE)
        else:
            return price * (1 - SLIPPAGE_RATE)

    # ──────────────────────────────────────────────
    # Order Execution
    # ──────────────────────────────────────────────

    def execute_order(self, order: Order, market_price: float) -> Trade | None:
        """
        Execute an order against the paper account.

        Args:
            order: The order to execute.
            market_price: Current market price of the stock.

        Returns:
            Trade object if execution succeeded, None if rejected.
        """
        if order.quantity <= 0:
            logger.warning(f"Rejected order: quantity must be positive ({order.quantity})")
            return None

        # Apply slippage to get fill price
        fill_price = self.apply_slippage(market_price, order.side)

        # Calculate fees
        fee_breakdown = self.calculate_fees(order.side, order.quantity, fill_price)
        total_fees = fee_breakdown["total"]

        if order.side == Side.BUY:
            # Check if we have enough cash
            gross_cost = fill_price * order.quantity
            total_cost = gross_cost + total_fees

            if total_cost > self.cash:
                # Reduce quantity to what we can afford
                affordable_qty = int(
                    (self.cash - total_fees) / fill_price
                )
                if affordable_qty <= 0:
                    logger.warning(
                        f"Rejected BUY {order.ticker}: insufficient cash "
                        f"(need ₹{total_cost:.2f}, have ₹{self.cash:.2f})"
                    )
                    return None
                order.quantity = affordable_qty
                fee_breakdown = self.calculate_fees(order.side, order.quantity, fill_price)
                total_fees = fee_breakdown["total"]
                gross_cost = fill_price * order.quantity
                total_cost = gross_cost + total_fees

            # Update cash
            self.cash -= total_cost
            net_cost = total_cost

            # Update position
            if order.ticker not in self.positions:
                self.positions[order.ticker] = Position(ticker=order.ticker)
            self.positions[order.ticker].update_on_buy(order.quantity, fill_price)

        else:  # SELL
            # Check if we have shares to sell
            pos = self.positions.get(order.ticker)
            if pos is None or pos.quantity <= 0:
                logger.warning(f"Rejected SELL {order.ticker}: no position held")
                return None

            if order.quantity > pos.quantity:
                order.quantity = pos.quantity  # Sell all held

            # Calculate realized P&L
            realized_pnl = order.quantity * (fill_price - pos.avg_price)
            self._realized_pnl += realized_pnl

            # Recalculate fees with adjusted quantity
            fee_breakdown = self.calculate_fees(order.side, order.quantity, fill_price)
            total_fees = fee_breakdown["total"]

            # Update cash (gross proceeds minus fees)
            gross_proceeds = fill_price * order.quantity
            self.cash += gross_proceeds - total_fees
            net_cost = -(gross_proceeds - total_fees)  # negative = cash in

            # Update position
            pos.update_on_sell(order.quantity)

        # Update order price to reflect market price
        order.price = market_price

        # Create trade record
        trade = Trade(
            order=order,
            fill_price=round(fill_price, 2),
            fees=round(total_fees, 2),
            net_cost=round(net_cost, 2),
            timestamp=order.timestamp,
        )

        self.trade_history.append(trade)
        self.daily_trade_count += 1

        logger.debug(
            f"Executed: {order.side.value} {order.quantity} {order.ticker} "
            f"@ ₹{fill_price:.2f} | Fees: ₹{total_fees:.2f} | "
            f"Cash: ₹{self.cash:.2f}"
        )

        return trade

    # ──────────────────────────────────────────────
    # Portfolio Queries
    # ──────────────────────────────────────────────

    def get_portfolio_value(self, current_prices: dict[str, float]) -> float:
        """Total portfolio value = cash + sum of position market values."""
        holdings_value = sum(
            pos.current_value(current_prices.get(ticker, pos.avg_price))
            for ticker, pos in self.positions.items()
            if pos.is_open
        )
        return self.cash + holdings_value

    def get_holdings_value(self, current_prices: dict[str, float]) -> float:
        """Total value of all stock holdings at current market prices."""
        return sum(
            pos.current_value(current_prices.get(ticker, pos.avg_price))
            for ticker, pos in self.positions.items()
            if pos.is_open
        )

    def get_unrealized_pnl(self, current_prices: dict[str, float]) -> float:
        """Total unrealized P&L across all positions."""
        return sum(
            pos.unrealized_pnl(current_prices.get(ticker, pos.avg_price))
            for ticker, pos in self.positions.items()
            if pos.is_open
        )

    def get_position(self, ticker: str) -> Position:
        """Get position for a ticker (creates empty one if not found)."""
        if ticker not in self.positions:
            self.positions[ticker] = Position(ticker=ticker)
        return self.positions[ticker]

    def has_open_positions(self) -> bool:
        """Check if any positions are currently open."""
        return any(pos.is_open for pos in self.positions.values())

    def close_all_positions(self, current_prices: dict[str, float]) -> list[Trade]:
        """
        Force close all open positions (end-of-day square-off).

        Args:
            current_prices: Current market prices for all stocks.

        Returns:
            List of trades executed for the square-off.
        """
        trades = []
        for ticker, pos in list(self.positions.items()):
            if pos.is_open:
                price = current_prices.get(ticker)
                if price is None:
                    logger.warning(f"No price for {ticker}, skipping square-off")
                    continue

                order = Order(
                    ticker=ticker,
                    side=Side.SELL,
                    quantity=pos.quantity,
                )
                trade = self.execute_order(order, price)
                if trade:
                    trades.append(trade)
                    logger.info(
                        f"Square-off: SELL {trade.quantity} {ticker} @ ₹{trade.fill_price:.2f}"
                    )
        return trades

    def snapshot(self, current_prices: dict[str, float]) -> dict:
        """Full portfolio snapshot for logging / observation."""
        return {
            "cash": round(self.cash, 2),
            "holdings_value": round(self.get_holdings_value(current_prices), 2),
            "portfolio_value": round(self.get_portfolio_value(current_prices), 2),
            "unrealized_pnl": round(self.get_unrealized_pnl(current_prices), 2),
            "realized_pnl": round(self._realized_pnl, 2),
            "daily_trade_count": self.daily_trade_count,
            "open_positions": {
                ticker: {
                    "quantity": pos.quantity,
                    "avg_price": round(pos.avg_price, 2),
                    "current_value": round(pos.current_value(
                        current_prices.get(ticker, pos.avg_price)
                    ), 2),
                    "unrealized_pnl": round(pos.unrealized_pnl(
                        current_prices.get(ticker, pos.avg_price)
                    ), 2),
                }
                for ticker, pos in self.positions.items()
                if pos.is_open
            },
        }
