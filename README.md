# DRL Trading System

> Deep Reinforcement Learning trading agent for the Indian stock market (NSE), 
> designed for **intraday** paper trading on 5 highly liquid stocks with ₹1,00,000 simulated capital.

## 🏗️ Architecture

```
Data Pipeline → Feature Store → Gymnasium Trading Env → DRL Agent (SB3)
                                                              ↓
                    Analytics ← Trade Logs ← Paper Broker ← Live Loop
```

**5 Phases:**
1. **Data Pipeline** — Historical 5-min OHLCV + 16 technical indicators
2. **Paper Broker** — Realistic Indian market fees (STT, GST, slippage, stamp duty)
3. **DRL Agent** — Custom Gymnasium env + Stable-Baselines3 (PPO/A2C/SAC)
4. **Live Paper Trading** — Scheduled 5-min loop during NSE market hours (9:15 AM - 3:30 PM)
5. **Analytics** — Sharpe, drawdown, win rate, overfitting detection

## 🚀 Quick Start

### 1. Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install yfinance pandas numpy pandas-ta-classic gymnasium stable-baselines3 \
    torch tensorboard apscheduler matplotlib plotly rich python-dateutil pytest pytz
```

### 2. Download Data
```bash
python scripts/download_data.py
```

### 3. Train Agent
```bash
# Local training (CPU)
python scripts/train.py --algo ppo --timesteps 500000

# Or use the Google Colab notebook for GPU training:
# notebooks/02_train_agent.ipynb
```

### 4. Paper Trade
```bash
python scripts/paper_trade.py --model models/<run_name>/ppo_final --algo ppo
```

### 5. Generate Report
```bash
python scripts/report.py
```

## 📁 Project Structure

```
drl-trading/
├── config/settings.py          # All constants & hyperparameters
├── src/
│   ├── data/                   # Data pipeline (fetch, indicators, normalize)
│   ├── broker/                 # Paper broker with Indian market fees
│   ├── env/                    # Gymnasium trading environment
│   ├── agent/                  # DRL training (PPO/A2C/SAC via SB3)
│   ├── live/                   # Live paper trading scheduler
│   └── analytics/              # Metrics, reports, visualizations
├── scripts/                    # CLI entry points
├── tests/                      # Unit tests (pytest)
├── models/                     # Saved model weights
├── notebooks/                  # Jupyter/Colab notebooks
└── db/trading.db               # SQLite trade database
```

## 📊 Trading Universe
| Stock | Ticker |
|-------|--------|
| Reliance Industries | RELIANCE.NS |
| HDFC Bank | HDFCBANK.NS |
| TCS | TCS.NS |
| Infosys | INFY.NS |
| ICICI Bank | ICICIBANK.NS |

## 🧠 Reward Function
Risk-adjusted composite reward (not raw P&L):
- **Sharpe Ratio** — annualized from 5-min returns
- **Drawdown Penalty** — triggers at >2% intraday drawdown
- **Concentration Penalty** — >50% in any single stock
- **Holding-at-close Penalty** — forces EOD square-off by 3:15 PM
- **Overtrading Penalty** — >20 trades/day

## 🧪 Testing
```bash
pytest tests/ -v
```

## 📈 Key Metrics Tracked
Sharpe Ratio • Sortino Ratio • Max Drawdown • Win Rate • Profit Factor • Calmar Ratio • Risk/Reward Ratio

## License
MIT
