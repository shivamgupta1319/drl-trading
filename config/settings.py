"""
Central configuration for the DRL Trading System.
All constants, paths, and hyperparameters in one place.
"""

from pathlib import Path
from enum import Enum

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DB_DIR = PROJECT_ROOT / "db"
DB_PATH = DB_DIR / "trading.db"
MODELS_DIR = PROJECT_ROOT / "models"
TB_LOG_DIR = PROJECT_ROOT / "tb_logs"

# Ensure directories exist
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, DB_DIR, MODELS_DIR, TB_LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# Trading Universe
# ──────────────────────────────────────────────
TICKERS = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "TCS.NS",
    "INFY.NS",
    "ICICIBANK.NS",
]

NUM_STOCKS = len(TICKERS)


# ──────────────────────────────────────────────
# Data Settings
# ──────────────────────────────────────────────
DATA_INTERVAL = "5m"         # 5-minute candles for intraday
DATA_LOOKBACK_DAYS = 59      # yfinance 5m limit is exactly 60 days
INDICATOR_WARMUP_BARS = 200  # Bars to skip for indicator NaN burn-in


# ──────────────────────────────────────────────
# Market Hours (IST)
# ──────────────────────────────────────────────
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30
SQUARE_OFF_HOUR = 15
SQUARE_OFF_MINUTE = 15       # Force close all positions at 3:15 PM
TRADING_INTERVAL_MINUTES = 5  # Decision frequency

# Approximate number of 5-min candles in a trading day
# (9:15 to 3:30 = 6h 15m = 375 min / 5 = 75 candles)
CANDLES_PER_DAY = 75


class TradingMode(Enum):
    INTRADAY = "intraday"
    DELIVERY = "delivery"

TRADING_MODE = TradingMode.INTRADAY


# ──────────────────────────────────────────────
# Capital & Risk
# ──────────────────────────────────────────────
INITIAL_CAPITAL = 100_000.0   # ₹1,00,000
BANKRUPTCY_THRESHOLD = 10_000.0  # Episode terminates below this
MAX_POSITION_PCT = 0.50       # Max 50% of capital in one stock
MAX_TRADES_PER_DAY = 20       # Overtrading threshold


# ──────────────────────────────────────────────
# Fee Model (Intraday — Indian Market)
# ──────────────────────────────────────────────
BROKERAGE_PER_ORDER = 20.0          # ₹20 flat per executed order
STT_INTRADAY_RATE = 0.00025         # 0.025% on sell-side only
SLIPPAGE_RATE = 0.0005              # 0.05% adverse on market price
EXCHANGE_TXN_RATE = 0.0000345       # 0.00345%
SEBI_CHARGES_RATE = 0.000001        # 0.0001%
GST_RATE = 0.18                     # 18% GST on brokerage
STAMP_DUTY_RATE = 0.00003           # 0.003% on buy-side


# ──────────────────────────────────────────────
# Technical Indicators Configuration
# ──────────────────────────────────────────────
INDICATOR_CONFIG = {
    # Momentum
    "rsi_period": 14,
    "stochrsi_period": 14,

    # Trend
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "ema_periods": [20, 50, 200],
    "adx_period": 14,

    # Volatility
    "bbands_period": 20,
    "bbands_std": 2.0,
    "atr_period": 14,

    # Volume
    "volume_sma_period": 20,
}

# List of indicator column names (populated by indicators.py)
INDICATOR_COLUMNS = [
    "rsi_14",
    "stochrsi_14",
    "macd", "macd_signal", "macd_hist",
    "ema_20", "ema_50", "ema_200",
    "adx_14",
    "bb_upper", "bb_mid", "bb_lower",
    "atr_14",
    "obv",
    "volume_sma_20",
    "vwap",
]

NUM_INDICATORS = len(INDICATOR_COLUMNS)


# ──────────────────────────────────────────────
# Reward Function Weights
# ──────────────────────────────────────────────
REWARD_SHARPE_WINDOW = 20               # Rolling window for Sharpe calc
REWARD_DRAWDOWN_PENALTY = 2.0           # λ₁ — penalty if drawdown > threshold
REWARD_DRAWDOWN_THRESHOLD = 0.02        # 2% intraday drawdown
REWARD_CONCENTRATION_PENALTY = 1.0      # λ₂ — penalty for >50% in one stock
REWARD_HOLDING_AT_CLOSE_PENALTY = 3.0   # λ₃ — penalty for positions past 3:15 PM
REWARD_OVERTRADING_PENALTY = 0.3        # λ₄ — per trade beyond MAX_TRADES_PER_DAY


# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
PPO_CONFIG = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
}

A2C_CONFIG = {
    "learning_rate": 7e-4,
    "n_steps": 5,
    "gamma": 0.99,
    "gae_lambda": 1.0,
    "ent_coef": 0.01,
}

SAC_CONFIG = {
    "learning_rate": 3e-4,
    "batch_size": 256,
    "gamma": 0.99,
    "tau": 0.005,
    "ent_coef": "auto",
}

DEFAULT_TOTAL_TIMESTEPS = 1_000_000
CHECKPOINT_INTERVAL = 10_000

# Train / Validation / Test split ratios (time-based)
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


# ──────────────────────────────────────────────
# Observation Space Layout
# ──────────────────────────────────────────────
# Per-stock features: [balance_ratio, holdings_ratio, unrealized_pnl_norm,
#                       price_norm, + NUM_INDICATORS indicator values]
PORTFOLIO_FEATURES = 3  # balance_ratio, holdings_ratio, unrealized_pnl_norm
PER_STOCK_FEATURES = 1 + NUM_INDICATORS  # price_norm + indicators
OBS_DIM = PORTFOLIO_FEATURES + (NUM_STOCKS * PER_STOCK_FEATURES)
