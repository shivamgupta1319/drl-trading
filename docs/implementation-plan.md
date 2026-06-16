# DRL Trading System — Implementation Plan

> **Goal:** Build a zero-cost Deep Reinforcement Learning trading system for NSE (Indian market), trained on historical data and deployed for 1-month live paper trading with ₹1,00,000 simulated capital.

## Plan Review & Key Findings

Your `plan.md` is well-structured and covers all the right concepts. After researching the current (June 2026) state of the ecosystem, here are the critical adjustments:

> [!IMPORTANT]
> **FinRL Recommendation Change:** Rather than using FinRL directly (which has dependency sprawl and its own abstraction layer), we'll build a **custom Gymnasium environment** with **Stable-Baselines3**. This gives us full control over the observation/action spaces, reward shaping, and debugging — which is critical for a production-grade system. FinRL is great for research notebooks, but fights you on customization.

> [!NOTE]
> **Library Updates:**
>
> - `pandas_ta` → Use **`pandas-ta-classic`** (actively maintained fork with 252+ indicators)
> - `nsepython` → Fragile scraper; use **`yfinance`** for historical + **`jugaad-data`/`nselib`** as live fallback
> - Use `gymnasium` (not legacy `gym`) for the RL environment
> - Python **3.10–3.11** (3.12+ has SB3 compatibility issues)

---

## Architecture Overview

```mermaid
graph TD
    A[Data Pipeline] -->|OHLCV + Indicators| B[Feature Store / SQLite]
    B -->|Normalized State| C[Gymnasium Trading Env]
    C -->|obs, reward, done| D[DRL Agent - SB3]
    D -->|action| C
    D -->|Trained Weights| E[Live Paper Trading Loop]
    E -->|Live Prices| F[Paper Broker]
    F -->|Trade Logs| B
    B -->|Analytics| G[Review Dashboard]

    style A fill:#4CAF50,color:#fff
    style C fill:#2196F3,color:#fff
    style D fill:#FF9800,color:#fff
    style F fill:#9C27B0,color:#fff
    style G fill:#E91E63,color:#fff
```

---

## Project Structure

```
drl-trading/
├── plan.md                          # Original plan (keep for reference)
├── pyproject.toml                   # Project config + dependencies
├── README.md                        # Project documentation
│
├── config/
│   └── settings.py                  # Central configuration (tickers, fees, paths)
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/                        # Phase 1: Data Pipeline
│   │   ├── __init__.py
│   │   ├── fetcher.py               # Historical + live data download
│   │   ├── indicators.py            # Technical indicator computation
│   │   ├── preprocessor.py          # Normalization, train/test split
│   │   └── store.py                 # SQLite read/write for OHLCV + features
│   │
│   ├── broker/                      # Phase 2: Paper Broker
│   │   ├── __init__.py
│   │   ├── paper_broker.py          # Core broker logic (execute, fees, slippage)
│   │   ├── portfolio.py             # Portfolio tracking (holdings, cash, P&L)
│   │   └── models.py               # Order, Trade, Position dataclasses
│   │
│   ├── env/                         # Phase 3: Gymnasium Environment
│   │   ├── __init__.py
│   │   ├── trading_env.py           # Custom Gymnasium Env class
│   │   └── rewards.py               # Reward functions (Sharpe, drawdown penalty)
│   │
│   ├── agent/                       # Phase 3: DRL Agent
│   │   ├── __init__.py
│   │   ├── trainer.py               # Training loop (SB3 PPO/A2C/SAC)
│   │   ├── evaluator.py             # Backtesting & walk-forward validation
│   │   └── hyperparams.py           # Hyperparameter configurations
│   │
│   ├── live/                        # Phase 4: Live Paper Trading
│   │   ├── __init__.py
│   │   ├── scheduler.py             # Market hours scheduler (9:15 AM - 3:30 PM IST)
│   │   ├── trading_loop.py          # Main live inference loop
│   │   └── logger.py                # Trade logging to SQLite
│   │
│   └── analytics/                   # Phase 5: Review & Analytics
│       ├── __init__.py
│       ├── metrics.py               # Drawdown, Sharpe, Win Rate, Risk/Reward
│       ├── reporter.py              # Generate performance reports
│       └── plots.py                 # Matplotlib/Plotly visualizations
│
├── models/                          # Saved model weights
│   └── .gitkeep
│
├── data/                            # Raw + processed data cache
│   ├── raw/
│   └── processed/
│
├── db/
│   └── trading.db                   # SQLite database (auto-created)
│
├── notebooks/                       # Jupyter/Colab notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_agent.ipynb         # For Google Colab GPU training
│   └── 03_analysis.ipynb
│
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_broker.py
│   ├── test_env.py
│   └── test_agent.py
│
└── scripts/
    ├── download_data.py             # One-shot historical data download
    ├── train.py                     # CLI training script
    ├── paper_trade.py               # CLI paper trading entry point
    └── report.py                    # Generate analytics report
```

---

## Proposed Changes (Phase by Phase)

---

### Phase 1: Data Pipeline ("The Eyes")

#### [NEW] [settings.py](file:///home/shivam/workspace/drl-trading/config/settings.py)

Central configuration module:

- **Tickers:** `RELIANCE.NS`, `HDFCBANK.NS`, `TCS.NS`, `INFY.NS`, `ICICIBANK.NS` (5 highly liquid NSE stocks)
- **Date Range:** ~2 years back (yfinance 5-min limit is ~730 days)
- **Interval:** `5m` (intraday focus)
- **Fee Schedule:** Brokerage ₹20/trade, STT 0.025% intraday (sell-side), slippage 0.05%
- **Initial Capital:** ₹1,00,000
- **Market Hours:** 9:15 AM – 3:30 PM IST; forced square-off at 3:15 PM
- **Trading Mode:** `INTRADAY` (all positions closed same day)

#### [NEW] [fetcher.py](file:///home/shivam/workspace/drl-trading/src/data/fetcher.py)

- `fetch_historical(ticker, start, end, interval)` → Downloads OHLCV via `yfinance`
- `fetch_live_price(ticker)` → Gets current price via `yfinance` (15-min delay; for intraday we'll supplement with `nselib` for tighter quotes)
- `fetch_intraday_history(ticker, days)` → Downloads 5-min OHLCV (~730 days max from yfinance)
- Built-in rate limiting (1 req/sec) and retry logic with exponential backoff
- Returns `pd.DataFrame` with standardized columns: `open, high, low, close, volume, adj_close`

#### [NEW] [indicators.py](file:///home/shivam/workspace/drl-trading/src/data/indicators.py)

Uses `pandas-ta-classic` to compute:

- **Momentum:** RSI(14), Stochastic RSI
- **Trend:** MACD(12,26,9), EMA(20,50,200), ADX(14)
- **Volatility:** Bollinger Bands(20,2), ATR(14)
- **Volume:** OBV, Volume SMA(20), VWAP
- Output: DataFrame with ~15 indicator columns appended

#### [NEW] [preprocessor.py](file:///home/shivam/workspace/drl-trading/src/data/preprocessor.py)

- `normalize_features()` → Min-Max scale indicators to `[0, 1]` range
- `create_train_test_split()` → Time-based split (80% train, 10% validation, 10% test) — **never random** for time-series
- `create_sliding_windows()` → Optional windowed observation for LSTM-based agents
- Drop NaN rows created by indicator lookback periods

#### [NEW] [store.py](file:///home/shivam/workspace/drl-trading/src/data/store.py)

SQLite persistence layer:

- **Tables:** `ohlcv`, `features`, `trades`, `daily_pnl`, `model_metadata`
- CRUD operations for all tables
- Upsert logic to avoid duplicates on re-download

---

### Phase 2: Paper Broker Engine ("The Simulator")

#### [NEW] [models.py](file:///home/shivam/workspace/drl-trading/src/broker/models.py)

Python `dataclass` models:

```python
@dataclass
class Order:
    ticker: str
    side: Literal["BUY", "SELL"]
    quantity: int
    order_type: Literal["MARKET", "LIMIT"]
    price: float  # requested price
    timestamp: datetime

@dataclass
class Trade:
    order: Order
    fill_price: float  # price after slippage
    fees: float        # brokerage + STT
    net_cost: float    # total deducted/credited
    timestamp: datetime

@dataclass
class Position:
    ticker: str
    quantity: int
    avg_price: float
    current_value: float
    unrealized_pnl: float
```

#### [NEW] [paper_broker.py](file:///home/shivam/workspace/drl-trading/src/broker/paper_broker.py)

Core simulation engine:

- `execute_order(order) → Trade` — Applies slippage (0.05% adverse), calculates fees (₹20 brokerage + STT), updates portfolio
- `get_portfolio_value()` — Cash + sum of (position × current_price) for all holdings
- **Fee Model (Intraday):**
  | Fee Type | Rate | Notes |
  |----------|------|-------|
  | Brokerage | ₹20 per executed order | Flat fee |
  | STT (Intraday) | 0.025% of sell-side value | Only on SELL |
  | Slippage | 0.05% adverse on market price | Simulates real fill |
  | Exchange Txn | 0.00345% | Both sides |
  | SEBI Charges | 0.0001% | Both sides |
  | GST on Brokerage | 18% of ₹20 = ₹3.6 | Per trade |
  | Stamp Duty | 0.003% | Buy-side only |

#### [NEW] [portfolio.py](file:///home/shivam/workspace/drl-trading/src/broker/portfolio.py)

- Tracks cash balance, open positions, trade history
- `snapshot()` → Returns full portfolio state as a dict (used by the environment as part of observation)
- `daily_pnl()` → End-of-day mark-to-market

---

### Phase 3: DRL Agent ("The Brain")

> [!IMPORTANT]
> **Design Decision: Custom Gymnasium Env vs FinRL**
> We build our own `gymnasium.Env` subclass. This gives us:
>
> 1. Full control over state normalization
> 2. Custom reward shaping (Sharpe + drawdown penalty)
> 3. Debuggability — we can log every step
> 4. No dependency on FinRL's abstraction layer

#### [NEW] [trading_env.py](file:///home/shivam/workspace/drl-trading/src/env/trading_env.py)

Custom `gymnasium.Env`:

**Observation Space** (`spaces.Box`, float32):

```
[
  balance_ratio,        # current_cash / initial_capital (normalized)
  holdings_ratio,       # portfolio_value / initial_capital
  unrealized_pnl_norm,  # normalized unrealized P&L
  price_norm,           # normalized current price
  rsi, macd, macd_signal, macd_hist,
  bb_upper, bb_mid, bb_lower,
  ema_20, ema_50, ema_200,
  adx, atr, obv_norm, volume_sma_ratio
]
# Shape: (num_stocks * (3 + num_indicators),)
```

All values normalized to `[-1, 1]` or `[0, 1]`.

**Action Space** (`spaces.Box`, continuous):

```
# For each stock: action ∈ [-1, 1]
#   action > 0 → BUY (action * max_shares)
#   action < 0 → SELL (|action| * held_shares)
#   action ≈ 0 → HOLD (dead zone: |action| < 0.1)
# Shape: (num_stocks,)
```

**Episode Structure (Intraday):**

- One episode = **one trading day** (9:15 AM – 3:30 PM = ~75 five-minute candles)
- `terminated = True` when balance drops below ₹10,000 (bankruptcy)
- `truncated = True` at 3:15 PM — forced square-off of all open positions
- Training iterates over all available trading days (~500 days of 5-min data)
- No positions carry overnight

#### [NEW] [rewards.py](file:///home/shivam/workspace/drl-trading/src/env/rewards.py)

Risk-adjusted reward function:

```python
def compute_reward(portfolio_values: list[float], window: int = 20) -> float:
    """
    Reward = Sharpe Ratio (annualized, rolling window)
           - λ₁ * max_drawdown_penalty
           - λ₂ * concentration_penalty  (>50% in one stock)
           - λ₃ * excessive_trading_penalty
    """
```

- **Sharpe Ratio:** `mean(returns) / std(returns) * sqrt(252 * 75)` over rolling window (annualized from 5-min bars)
- **Drawdown Penalty:** λ₁=2.0 if intraday drawdown > 2% of starting capital
- **Concentration Penalty:** λ₂=1.0 if any single stock > 50% of portfolio
- **Holding-at-close Penalty:** λ₃=3.0 for any position still open past 3:15 PM (forces the agent to learn EOD square-off)
- **Overtrading Penalty:** λ₄=0.3 per trade beyond 20 trades/day (prevents churning)

#### [NEW] [trainer.py](file:///home/shivam/workspace/drl-trading/src/agent/trainer.py)

Training pipeline:

1. Create `DummyVecEnv` wrapping `TradingEnv`
2. Apply `VecNormalize` for observation normalization
3. Train with **PPO** as primary algorithm (stable, good default)
4. Also train **A2C** and **SAC** for comparison
5. Save model checkpoints every 10K steps
6. Log to TensorBoard for monitoring
7. Hyperparameters:
   ```python
   PPO_CONFIG = {
       "learning_rate": 3e-4,
       "n_steps": 2048,
       "batch_size": 64,
       "n_epochs": 10,
       "gamma": 0.99,
       "gae_lambda": 0.95,
       "clip_range": 0.2,
       "ent_coef": 0.01,
       "total_timesteps": 1_000_000,
   }
   ```

#### [NEW] [evaluator.py](file:///home/shivam/workspace/drl-trading/src/agent/evaluator.py)

- `backtest(model, test_data)` → Run trained model on unseen test data
- `walk_forward_validation(model, data, window)` → Rolling validation
- Compare vs. **Buy-and-Hold** benchmark
- Output: Sharpe, Max Drawdown, Win Rate, Profit Factor, CAGR

---

### Phase 4: Live Paper Trading Loop

#### [NEW] [scheduler.py](file:///home/shivam/workspace/drl-trading/src/live/scheduler.py)

- Market hours: 9:15 AM – 3:30 PM IST (Mon–Fri)
- Uses `APScheduler` for cron-like scheduling
- Pre-market warm-up at 9:10 AM (load model, fetch opening data)
- **3:15 PM: Force square-off** all open positions (intraday rule)
- Post-market teardown at 3:35 PM (compute daily P&L, log to DB)
- Holiday calendar awareness (skip NSE holidays)

#### [NEW] [trading_loop.py](file:///home/shivam/workspace/drl-trading/src/live/trading_loop.py)

Main loop (every 5 minutes during market hours):

```
1. Fetch live prices for all 5 stocks
2. Compute indicators on latest data window
3. Normalize → build observation vector
4. Feed to trained model → get action
5. Translate action to Order objects
6. Execute via PaperBroker
7. Log trade to SQLite
8. Print status to console
```

#### [NEW] [logger.py](file:///home/shivam/workspace/drl-trading/src/live/logger.py)

- Structured logging (Python `logging` + SQLite writes)
- Every trade logged with: timestamp, ticker, side, qty, price, fees, portfolio_value
- Daily summary logged at EOD

---

### Phase 5: Review & Analytics

#### [NEW] [metrics.py](file:///home/shivam/workspace/drl-trading/src/analytics/metrics.py)

Compute from trade database:

- **Maximum Drawdown** — peak-to-trough decline
- **Sharpe Ratio** — annualized risk-adjusted return
- **Sortino Ratio** — downside-only risk measure
- **Win Rate** — % of profitable trades
- **Profit Factor** — gross_profit / gross_loss
- **Average Win / Average Loss** — risk/reward ratio
- **CAGR** — compound annual growth rate
- **Calmar Ratio** — CAGR / Max Drawdown

#### [NEW] [reporter.py](file:///home/shivam/workspace/drl-trading/src/analytics/reporter.py)

- Generate markdown report with all metrics
- Compare backtest vs. paper trading results (overfitting detection)
- Export to PDF (optional)

#### [NEW] [plots.py](file:///home/shivam/workspace/drl-trading/src/analytics/plots.py)

Using `matplotlib` + `plotly`:

- Equity curve (portfolio value over time)
- Drawdown chart
- Trade distribution (win/loss histogram)
- Returns heatmap (by day/week)
- Action distribution (buy/sell/hold frequency)

---

## Resolved Decisions

| Question             | Decision                                                              |
| -------------------- | --------------------------------------------------------------------- |
| **Q1: Stocks**       | 5 highly liquid NSE stocks (RELIANCE, HDFCBANK, TCS, INFY, ICICIBANK) |
| **Q2: Trading Mode** | **Intraday** — 5-min candles, all positions closed by 3:15 PM         |
| **Q3: Training**     | **Google Colab** — GPU-accelerated training via notebook              |
| **Q4: Retraining**   | **Manual script** — `scripts/retrain.py` run on-demand                |

---

## Tech Stack (Validated)

| Component       | Library                 | Version   | Notes                           |
| --------------- | ----------------------- | --------- | ------------------------------- |
| Language        | Python                  | 3.10–3.11 | 3.12+ has SB3 issues            |
| Historical Data | `yfinance`              | Latest    | NSE via `.NS` suffix            |
| Live Data       | `yfinance` / `nselib`   | Latest    | With rate limiting              |
| Indicators      | `pandas-ta-classic`     | 0.6.20    | Community fork, 252+ indicators |
| RL Environment  | `gymnasium`             | Latest    | Not legacy `gym`                |
| RL Algorithms   | `stable-baselines3`     | Latest    | PPO, A2C, SAC                   |
| Deep Learning   | `PyTorch`               | Latest    | Backend for SB3                 |
| Database        | `sqlite3`               | Built-in  | Zero-cost persistence           |
| Scheduling      | `APScheduler`           | Latest    | Cron-like market hours          |
| Visualization   | `matplotlib` + `plotly` | Latest    | Static + interactive charts     |
| Monitoring      | `tensorboard`           | Latest    | Training curves                 |
| Testing         | `pytest`                | Latest    | Unit + integration tests        |

---

## Build Order

The phases will be built sequentially, with each phase testable independently:

| Step | Phase                    | Estimated Time | Deliverable                                          |
| ---- | ------------------------ | -------------- | ---------------------------------------------------- |
| 1    | Project Setup            | 15 min         | `pyproject.toml`, directory structure, config        |
| 2    | Data Pipeline            | 1 hr           | Download data, compute indicators, store in SQLite   |
| 3    | Paper Broker             | 1 hr           | Broker with full fee model, unit tests               |
| 4    | Trading Environment      | 1.5 hr         | Gymnasium env, reward functions, `check_env` passing |
| 5    | DRL Agent Training       | 1 hr           | Train PPO/A2C/SAC, save weights, TensorBoard logs    |
| 6    | Backtesting & Evaluation | 45 min         | Walk-forward validation, benchmark comparison        |
| 7    | Live Paper Trading       | 1 hr           | Scheduled loop, trade logging                        |
| 8    | Analytics Dashboard      | 45 min         | Metrics, reports, visualizations                     |
| 9    | Polish & Documentation   | 30 min         | README, notebooks, final tests                       |

---

## Verification Plan

### Automated Tests

```bash
# Run full test suite
pytest tests/ -v

# Validate Gymnasium environment
python -c "from stable_baselines3.common.env_checker import check_env; from src.env.trading_env import TradingEnv; check_env(TradingEnv(...))"

# Quick training smoke test (1000 steps)
python scripts/train.py --timesteps 1000 --algo ppo
```

### Manual Verification

- **Data Pipeline:** Visually inspect downloaded OHLCV + indicators in a Jupyter notebook
- **Broker:** Place manual test orders and verify fee calculations match expected values
- **Training:** Monitor TensorBoard for reward convergence
- **Paper Trading:** Run for 1 trading day and verify trade log entries in SQLite
- **Analytics:** Generate report and visually inspect equity curve / drawdown charts
