"""
Data models for the trading system: Order, Trade, Position.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


@dataclass
class Order:
    """A request to buy or sell shares."""
    ticker: str
    side: Side
    quantity: int
    order_type: OrderType = OrderType.MARKET
    price: float = 0.0       # requested price (0 = market)
    timestamp: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if isinstance(self.side, str):
            self.side = Side(self.side)
        if isinstance(self.order_type, str):
            self.order_type = OrderType(self.order_type)


@dataclass
class Trade:
    """A filled order with actual execution details."""
    order: Order
    fill_price: float         # price after slippage
    fees: float               # total fees (brokerage + STT + GST + ...)
    net_cost: float            # total cash impact (positive = deducted, negative = credited)
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def ticker(self) -> str:
        return self.order.ticker

    @property
    def side(self) -> Side:
        return self.order.side

    @property
    def quantity(self) -> int:
        return self.order.quantity

    @property
    def gross_value(self) -> float:
        return self.fill_price * self.quantity

    def to_dict(self) -> dict:
        """Serialize for SQLite storage."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "ticker": self.ticker,
            "side": self.side.value,
            "quantity": self.quantity,
            "requested_price": self.order.price,
            "fill_price": self.fill_price,
            "fees": round(self.fees, 2),
            "net_cost": round(self.net_cost, 2),
        }


@dataclass
class Position:
    """A current holding in a stock."""
    ticker: str
    quantity: int = 0
    avg_price: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.quantity > 0

    def current_value(self, market_price: float) -> float:
        return self.quantity * market_price

    def unrealized_pnl(self, market_price: float) -> float:
        return self.quantity * (market_price - self.avg_price)

    def update_on_buy(self, quantity: int, price: float) -> None:
        """Update position after a buy fill."""
        total_cost = (self.avg_price * self.quantity) + (price * quantity)
        self.quantity += quantity
        self.avg_price = total_cost / self.quantity if self.quantity > 0 else 0.0

    def update_on_sell(self, quantity: int) -> float:
        """Update position after a sell fill. Returns realized P&L per share."""
        if quantity > self.quantity:
            raise ValueError(
                f"Cannot sell {quantity} shares of {self.ticker}, "
                f"only holding {self.quantity}"
            )
        self.quantity -= quantity
        if self.quantity == 0:
            self.avg_price = 0.0
        # Realized P&L is tracked by the broker, not here
        return self.avg_price
