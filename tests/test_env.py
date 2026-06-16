"""
Test the Gymnasium trading environment with SB3's env_checker.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from config.settings import NUM_STOCKS, INDICATOR_COLUMNS, OBS_DIM
from src.env.trading_env import TradingEnv


def _make_dummy_env():
    """Create a TradingEnv with synthetic data for testing."""
    tickers = ["STOCK_A", "STOCK_B", "STOCK_C", "STOCK_D", "STOCK_E"]
    num_bars = 500
    num_indicators = len(INDICATOR_COLUMNS)
    np.random.seed(42)

    data = {}
    prices = {}
    for ticker in tickers:
        # Random normalized indicator values
        data[ticker] = np.random.rand(num_bars, num_indicators).astype(np.float32)
        # Random walk prices around 2000
        price_changes = np.random.randn(num_bars) * 10
        prices[ticker] = (2000 + np.cumsum(price_changes)).astype(np.float32)
        prices[ticker] = np.maximum(prices[ticker], 100)  # Floor at ₹100

    # Create 5 trading days of 75 candles each + some smaller days
    trading_days = []
    for i in range(6):
        start = i * 75
        end = min(start + 75, num_bars)
        if end - start >= 10:
            trading_days.append(list(range(start, end)))

    env = TradingEnv(
        data=data,
        prices=prices,
        trading_days=trading_days,
        initial_capital=100_000.0,
    )
    return env


class TestTradingEnv:
    """Test Gymnasium environment contract."""

    def test_env_creation(self):
        env = _make_dummy_env()
        assert env.observation_space.shape == (OBS_DIM,)
        assert env.action_space.shape == (NUM_STOCKS,)

    def test_reset_returns_valid_obs(self):
        env = _make_dummy_env()
        obs, info = env.reset(seed=42)
        assert obs.shape == (OBS_DIM,)
        assert env.observation_space.contains(obs), f"Obs out of bounds: {obs}"
        assert "day_idx" in info

    def test_step_returns_correct_tuple(self):
        env = _make_dummy_env()
        obs, _ = env.reset(seed=42)

        action = env.action_space.sample()
        result = env.step(action)
        assert len(result) == 5  # obs, reward, terminated, truncated, info
        obs, reward, terminated, truncated, info = result
        assert obs.shape == (OBS_DIM,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert "portfolio_value" in info

    def test_hold_action_doesnt_trade(self):
        env = _make_dummy_env()
        env.reset(seed=42)

        # Action near zero = HOLD
        action = np.zeros(NUM_STOCKS, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        assert info["trades_this_step"] == 0

    def test_buy_action_creates_position(self):
        env = _make_dummy_env()
        env.reset(seed=42)

        # Strong buy signal for first stock
        action = np.zeros(NUM_STOCKS, dtype=np.float32)
        action[0] = 0.5  # Buy 50% of cash
        _, _, _, _, info = env.step(action)
        assert info["trades_this_step"] >= 1

    def test_episode_runs_to_completion(self):
        env = _make_dummy_env()
        obs, _ = env.reset(seed=42)

        done = False
        steps = 0
        while not done:
            action = env.action_space.sample() * 0.1  # Small random actions
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
            if steps > 200:  # Safety break
                break

        assert done, f"Episode didn't terminate after {steps} steps"
        assert steps > 0

    def test_no_nan_in_observations(self):
        env = _make_dummy_env()
        obs, _ = env.reset(seed=42)

        for _ in range(20):
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            assert not np.any(np.isnan(obs)), f"NaN in observation: {obs}"
            assert not np.any(np.isinf(obs)), f"Inf in observation: {obs}"
            if terminated or truncated:
                break

    def test_sb3_env_checker(self):
        """Run Stable-Baselines3's official environment checker."""
        from stable_baselines3.common.env_checker import check_env
        env = _make_dummy_env()
        # check_env raises an exception if the env is invalid
        check_env(env, warn=True)
