# DRL Trading System — Task Tracker

## Step 1: Project Setup

- [ ] Create directory structure
- [ ] Create `pyproject.toml` with all dependencies
- [ ] Create `config/settings.py` with all constants
- [ ] Create all `__init__.py` files
- [ ] Create `.gitignore`

## Step 2: Data Pipeline (Phase 1)

- [ ] `src/data/fetcher.py` — yfinance download + live price
- [ ] `src/data/indicators.py` — Technical indicators via pandas-ta-classic
- [ ] `src/data/preprocessor.py` — Normalization + time-split
- [ ] `src/data/store.py` — SQLite persistence layer
- [ ] `scripts/download_data.py` — CLI data download script
- [ ] Verify: download sample data and inspect

## Step 3: Paper Broker (Phase 2)

- [ ] `src/broker/models.py` — Order, Trade, Position dataclasses
- [ ] `src/broker/paper_broker.py` — Execution engine with intraday fees
- [ ] `src/broker/portfolio.py` — Portfolio tracking + P&L
- [ ] `tests/test_broker.py` — Unit tests for fee calculations

## Step 4: Trading Environment (Phase 3a)

- [ ] `src/env/rewards.py` — Reward functions
- [ ] `src/env/trading_env.py` — Gymnasium env class
- [ ] `tests/test_env.py` — Env validation with `check_env`

## Step 5: DRL Agent (Phase 3b)

- [x] `src/agent/hyperparams.py` — PPO/A2C/SAC configs
- [x] `src/agent/trainer.py` — Training pipeline with SB3
- [x] `src/agent/evaluator.py` — Backtesting + walk-forward
- [x] `scripts/train.py` — CLI training script
- [x] `notebooks/02_train_agent.ipynb` — Colab training notebook
- [x] `scripts/evaluate.py` — Backtest evaluation script (Newly Added)

## Step 6: Live Paper Trading (Phase 4)

- [x] `src/live/logger.py` — Trade + daily logging
- [x] `src/live/scheduler.py` — Market hours scheduler
- [x] `src/live/trading_loop.py` — Main inference loop
- [x] `scripts/paper_trade.py` — CLI entry point

## Step 7: Analytics (Phase 5)

- [ ] `src/analytics/metrics.py` — Performance metrics
- [ ] `src/analytics/reporter.py` — Report generation
- [ ] `src/analytics/plots.py` — Visualizations
- [ ] `scripts/report.py` — CLI report script

## Step 8: Polish & Documentation

- [ ] `README.md` — Project documentation
- [ ] `scripts/retrain.py` — Manual retraining script
- [ ] Final test pass
