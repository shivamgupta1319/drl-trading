"""
Unit tests for the Paper Broker — validates fee calculations,
order execution, position tracking, and square-off.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from src.broker.models import Order, Side, Position
from src.broker.paper_broker import PaperBroker
from config.settings import BROKERAGE_PER_ORDER, GST_RATE


class TestFeeCalculation:
    """Test the intraday fee model."""

    def setup_method(self):
        self.broker = PaperBroker(initial_capital=100_000.0)

    def test_buy_fees_include_brokerage_and_stamp(self):
        fees = self.broker.calculate_fees(Side.BUY, 10, 2000.0)
        assert fees["brokerage"] == BROKERAGE_PER_ORDER
        assert fees["gst"] == pytest.approx(BROKERAGE_PER_ORDER * GST_RATE, abs=0.01)
        assert fees["stt"] == 0.0  # STT only on sell for intraday
        assert fees["stamp_duty"] > 0  # Stamp duty on buy
        assert fees["total"] > BROKERAGE_PER_ORDER  # Total > just brokerage

    def test_sell_fees_include_stt(self):
        fees = self.broker.calculate_fees(Side.SELL, 10, 2000.0)
        assert fees["stt"] > 0  # STT on sell side
        assert fees["stamp_duty"] == 0  # No stamp duty on sell

    def test_fee_proportional_to_trade_value(self):
        fees_small = self.broker.calculate_fees(Side.SELL, 1, 100.0)
        fees_large = self.broker.calculate_fees(Side.SELL, 100, 100.0)
        # STT and exchange fees should be proportional
        assert fees_large["stt"] > fees_small["stt"]


class TestOrderExecution:
    """Test order execution and portfolio updates."""

    def setup_method(self):
        self.broker = PaperBroker(initial_capital=100_000.0)

    def test_buy_reduces_cash(self):
        order = Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=5)
        trade = self.broker.execute_order(order, market_price=2500.0)
        assert trade is not None
        assert self.broker.cash < 100_000.0

    def test_buy_creates_position(self):
        order = Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=5)
        self.broker.execute_order(order, market_price=2500.0)
        pos = self.broker.get_position("RELIANCE.NS")
        assert pos.quantity == 5
        assert pos.avg_price > 0

    def test_sell_without_position_rejected(self):
        order = Order(ticker="RELIANCE.NS", side=Side.SELL, quantity=5)
        trade = self.broker.execute_order(order, market_price=2500.0)
        assert trade is None

    def test_buy_then_sell(self):
        # Buy
        buy_order = Order(ticker="TCS.NS", side=Side.BUY, quantity=10)
        self.broker.execute_order(buy_order, market_price=3500.0)
        cash_after_buy = self.broker.cash

        # Sell
        sell_order = Order(ticker="TCS.NS", side=Side.SELL, quantity=10)
        trade = self.broker.execute_order(sell_order, market_price=3500.0)
        assert trade is not None
        assert self.broker.cash > cash_after_buy  # Got money back

        pos = self.broker.get_position("TCS.NS")
        assert pos.quantity == 0

    def test_slippage_applied(self):
        order = Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=1)
        trade = self.broker.execute_order(order, market_price=2500.0)
        # Buy slippage = price * (1 + 0.0005) = 2501.25
        assert trade.fill_price > 2500.0

    def test_insufficient_cash_adjusts_quantity(self):
        broker = PaperBroker(initial_capital=1000.0)
        order = Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=100)
        trade = broker.execute_order(order, market_price=2500.0)
        # Can't afford 100 shares at ₹2500, should be None (0 affordable)
        assert trade is None

    def test_zero_quantity_rejected(self):
        order = Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=0)
        trade = self.broker.execute_order(order, market_price=2500.0)
        assert trade is None


class TestPortfolioTracking:
    """Test portfolio value and P&L calculations."""

    def setup_method(self):
        self.broker = PaperBroker(initial_capital=100_000.0)

    def test_initial_portfolio_value(self):
        prices = {"RELIANCE.NS": 2500.0}
        value = self.broker.get_portfolio_value(prices)
        assert value == 100_000.0

    def test_portfolio_value_with_position(self):
        order = Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=10)
        self.broker.execute_order(order, market_price=2500.0)

        prices = {"RELIANCE.NS": 2600.0}
        value = self.broker.get_portfolio_value(prices)
        # Should be approximately 100K (cash + holdings)
        assert value > 0

    def test_unrealized_pnl_positive(self):
        order = Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=10)
        self.broker.execute_order(order, market_price=2500.0)

        prices = {"RELIANCE.NS": 2600.0}  # Price went up
        pnl = self.broker.get_unrealized_pnl(prices)
        assert pnl > 0  # Should be profitable

    def test_close_all_positions(self):
        # Buy two stocks
        self.broker.execute_order(
            Order(ticker="RELIANCE.NS", side=Side.BUY, quantity=5), 2500.0
        )
        self.broker.execute_order(
            Order(ticker="TCS.NS", side=Side.BUY, quantity=3), 3500.0
        )
        assert self.broker.has_open_positions()

        # Square off
        prices = {"RELIANCE.NS": 2550.0, "TCS.NS": 3450.0}
        trades = self.broker.close_all_positions(prices)
        assert len(trades) == 2
        assert not self.broker.has_open_positions()


class TestPosition:
    """Test Position dataclass methods."""

    def test_update_on_buy(self):
        pos = Position(ticker="TEST.NS")
        pos.update_on_buy(10, 100.0)
        assert pos.quantity == 10
        assert pos.avg_price == 100.0

        # Buy more at different price (average up)
        pos.update_on_buy(10, 120.0)
        assert pos.quantity == 20
        assert pos.avg_price == pytest.approx(110.0)

    def test_update_on_sell(self):
        pos = Position(ticker="TEST.NS", quantity=20, avg_price=110.0)
        pos.update_on_sell(10)
        assert pos.quantity == 10
        assert pos.avg_price == 110.0  # Avg price doesn't change on partial sell

    def test_sell_all_resets_avg_price(self):
        pos = Position(ticker="TEST.NS", quantity=10, avg_price=100.0)
        pos.update_on_sell(10)
        assert pos.quantity == 0
        assert pos.avg_price == 0.0

    def test_oversell_raises(self):
        pos = Position(ticker="TEST.NS", quantity=5, avg_price=100.0)
        with pytest.raises(ValueError):
            pos.update_on_sell(10)
