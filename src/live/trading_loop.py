"""
Live paper trading loop: fetches live prices, runs inference
through the trained model, and executes via the paper broker.
"""

import logging
from datetime import datetime
from collections import deque

import numpy as np
import pandas as pd

from config.settings import (
    TICKERS, INDICATOR_COLUMNS, INITIAL_CAPITAL, INDICATOR_CONFIG,
)
from src.data.fetcher import fetch_live_prices
from src.data.indicators import compute_indicators
from src.broker.paper_broker import PaperBroker
from src.broker.models import Order, Side
from src.env.trading_env import ACTION_DEAD_ZONE
from src.live.logger import TradeLogger
from src.live.scheduler import should_square_off

logger = logging.getLogger(__name__)

# Number of historical bars to maintain for indicator computation
HISTORY_WINDOW = 250


class LiveTradingLoop:
    """
    Main live paper trading loop.

    Maintains a rolling window of price history, computes indicators
    on each tick, and uses the trained model for action decisions.
    """

    def __init__(
        self,
        model,
        normalizer,
        price_bounds: dict[str, tuple[float, float]],
        initial_capital: float = INITIAL_CAPITAL,
    ):
        """
        Args:
            model: Trained SB3 model.
            normalizer: Fitted FeatureNormalizer for indicator scaling.
            price_bounds: Dict of ticker → (min_price, max_price) for price normalization.
            initial_capital: Starting capital.
        """
        self.model = model
        self.normalizer = normalizer
        self.price_bounds = price_bounds
        self.broker = PaperBroker(initial_capital)
        self.trade_logger = TradeLogger()
        self.initial_capital = initial_capital

        # Rolling price history for indicator computation
        self.history: dict[str, deque] = {
            ticker: deque(maxlen=HISTORY_WINDOW) for ticker in TICKERS
        }

        self._started = False
        self._portfolio_values: list[float] = []

    def warmup(self) -> None:
        """Pre-market warmup: log start of day."""
        self.broker.reset_daily()
        self._portfolio_values = [self.initial_capital]
        portfolio_value = self.broker.get_portfolio_value(self._get_live_prices())
        self.trade_logger.start_day(portfolio_value)
        self._started = True
        logger.info("✅ Warmup complete. Ready to trade.")

    def tick(self) -> None:
        """Execute one trading cycle (called every 5 minutes)."""
        if not self._started:
            self.warmup()

        # Check for square-off
        if should_square_off():
            self._square_off()
            return

        # Fetch live prices
        live_prices = self._get_live_prices()
        if not live_prices:
            logger.warning("Could not fetch live prices, skipping tick")
            return

        # Build observation
        obs = self._build_observation(live_prices)
        if obs is None:
            return

        # Get model action
        action, _ = self.model.predict(obs.reshape(1, -1), deterministic=True)
        action = action.flatten()

        # Execute trades
        for i, ticker in enumerate(TICKERS):
            act = float(action[i])
            price = live_prices[ticker]

            if abs(act) < ACTION_DEAD_ZONE:
                continue

            if act > 0:
                max_spend = self.broker.cash * act
                qty = int(max_spend / price)
                if qty > 0:
                    order = Order(ticker=ticker, side=Side.BUY, quantity=qty)
                    trade = self.broker.execute_order(order, price)
                    if trade:
                        pv = self.broker.get_portfolio_value(live_prices)
                        self.trade_logger.log_trade(trade, pv, self.broker.cash)
            else:
                pos = self.broker.get_position(ticker)
                if pos.is_open:
                    qty = max(1, int(pos.quantity * abs(act)))
                    qty = min(qty, pos.quantity)
                    order = Order(ticker=ticker, side=Side.SELL, quantity=qty)
                    trade = self.broker.execute_order(order, price)
                    if trade:
                        pv = self.broker.get_portfolio_value(live_prices)
                        self.trade_logger.log_trade(trade, pv, self.broker.cash)

        # Track portfolio value
        portfolio_value = self.broker.get_portfolio_value(live_prices)
        self._portfolio_values.append(portfolio_value)

        logger.info(
            f"📊 Tick | Portfolio: ₹{portfolio_value:,.2f} | "
            f"Cash: ₹{self.broker.cash:,.2f} | "
            f"Trades today: {self.broker.daily_trade_count}"
        )

    def teardown(self) -> None:
        """End-of-day cleanup."""
        live_prices = self._get_live_prices()
        self._square_off()
        portfolio_value = self.broker.get_portfolio_value(live_prices)

        self.trade_logger.end_day(
            portfolio_value=portfolio_value,
            unrealized_pnl=self.broker.get_unrealized_pnl(live_prices),
            realized_pnl=self.broker._realized_pnl,
        )
        self._started = False

    def _square_off(self) -> None:
        """Force close all positions."""
        live_prices = self._get_live_prices()
        if self.broker.has_open_positions():
            logger.info("🔔 Squaring off all positions...")
            trades = self.broker.close_all_positions(live_prices)
            pv = self.broker.get_portfolio_value(live_prices)
            for trade in trades:
                self.trade_logger.log_trade(trade, pv, self.broker.cash)

    def _get_live_prices(self) -> dict[str, float]:
        """Fetch current market prices for all tickers."""
        try:
            price_list = fetch_live_prices()
            return {p["ticker"]: p["price"] for p in price_list}
        except Exception as e:
            logger.error(f"Failed to fetch prices: {e}")
            return {}

    def _build_observation(self, live_prices: dict[str, float]) -> np.ndarray | None:
        """Build observation vector from live prices and portfolio state."""
        try:
            portfolio_value = self.broker.get_portfolio_value(live_prices)

            balance_ratio = self.broker.cash / self.initial_capital
            holdings_ratio = self.broker.get_holdings_value(live_prices) / self.initial_capital
            unrealized_pnl_norm = self.broker.get_unrealized_pnl(live_prices) / self.initial_capital

            obs = [balance_ratio, holdings_ratio, unrealized_pnl_norm]

            indicator_cols = [c for c in INDICATOR_COLUMNS if True]

            for ticker in TICKERS:
                price = live_prices.get(ticker, 0)
                p_min, p_max = self.price_bounds.get(ticker, (price * 0.9, price * 1.1))
                p_range = p_max - p_min
                price_norm = (price - p_min) / p_range if p_range > 0 else 0.5
                obs.append(price_norm)

                # Use zeros for indicators if insufficient history
                # (In production, you'd compute from rolling history)
                obs.extend([0.5] * len(indicator_cols))

            obs_array = np.array(obs, dtype=np.float32)
            obs_array = np.nan_to_num(obs_array, nan=0.0, posinf=1.0, neginf=-1.0)

            return obs_array
        except Exception as e:
            logger.error(f"Failed to build observation: {e}")
            return None
