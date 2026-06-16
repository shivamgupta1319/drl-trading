## 🛠️ The Zero-Cost Tech Stack

To keep costs at zero, you will run this locally on your machine or on a free cloud tier.

- **Programming Language:** Python 3.10+
- **Live Market Data:** `nsepython` (a free, open-source wrapper that scrapes NSE publicly available data) or `yfinance` (for 15-minute delayed data, which is fine for swing trading).
- **AI/ML Framework:** `FinRL` (The best open-source framework for financial reinforcement learning) + `PyTorch`.
- **Database:** `SQLite` (Built into Python, zero cost, perfect for storing trade logs and historical data locally).
- **Compute/Deployment:** Run locally on your laptop or use **Google Colab** (free tier gives you access to a GPU for training your AI).

---

## Phase 1: Data Pipeline (The "Eyes" of the AI)

Before the AI can learn, it needs to see the market.

1. **Fetch Historical Data (For Initial Learning):** Use `yfinance` to download 5–10 years of daily/hourly data for the Nifty 50 or 5 highly liquid stocks (e.g., Reliance, HDFC Bank, TCS).
2. **Fetch Live Data (For Paper Trading):**
   Use `nsepython` to ping the NSE servers every few minutes to get current market prices. _(Note: Do not ping the NSE server every second, or your IP will be temporarily banned. A 1-minute to 5-minute interval is safe)._
3. **Feature Engineering:**
   The AI cannot just look at raw prices. You must calculate and feed it technical indicators. Use the `pandas_ta` library to automatically calculate:

- RSI (Momentum)
- MACD (Trend)
- Bollinger Bands (Volatility)
- Volume Moving Averages

---

## Phase 2: The Mock Broker Engine (The Simulator)

Since you aren't using a real broker, you have to build the rules of the game so the AI doesn't cheat itself.

1. **Initialize the Account:** Create a Python class `PaperBroker` with an initial balance of ₹1,00,000.
2. **Order Execution:** When the AI says "BUY 10 shares of Reliance at Market", the `PaperBroker` fetches the live price from `nsepython`, deducts the cash from the ₹1 Lakh, and adds the stock to a virtual portfolio dictionary.
3. **The Reality Check (CRITICAL):** You must program your mock broker to deduct hypothetical Indian taxes and fees from the ₹1 Lakh on every trade. If you don't do this, the AI will learn a strategy that fails in real life. Deduct:

- **Brokerage:** ₹20 per trade (industry standard).
- **STT (Securities Transaction Tax):** 0.1% for equity delivery or 0.025% for intraday.
- **Slippage:** Add a 0.05% penalty to the execution price to simulate the gap between the quote and actual fill.

---

## Phase 3: AI Brain Setup (Deep Reinforcement Learning)

This is where the platform learns to maximize profit and minimize loss. We will use a standard DRL architecture.

- **The State (What the AI sees):** The current account balance, the stocks currently held, the live price, and the technical indicators from Phase 1.
- **The Action (What the AI does):** A continuous number array deciding whether to Buy, Sell, or Hold, and what percentage of the ₹1 Lakh to allocate.
- **The Reward Function (How the AI learns):** **Do not reward pure profit.** Reward the **Sharpe Ratio** (Risk-adjusted return).
- _Good Reward:_ Making ₹500 with low volatility.
- _Heavy Punishment:_ Losing ₹1,000, or risking 50% of the account on one trade (Drawdown penalty). This forces the AI to learn risk management.

**Action Step:** Train this model on Google Colab using your 5-year historical data. It will simulate thousands of trades, fail repeatedly, and eventually learn a profitable baseline strategy. Download the trained weights to your local machine.

---

## Phase 4: The 1-Month Live Paper Trading Loop

Now, we deploy the trained AI into the live, 1-month trial using your ₹1 Lakh mock capital.

1. **The Trading Loop:** Write a Python script using the `schedule` library.

- At 9:15 AM IST: Wake up the AI.
- Every 5 Minutes: Fetch live price via `nsepython` $\rightarrow$ Pass to AI $\rightarrow$ AI decides action $\rightarrow$ `PaperBroker` executes and logs to SQLite database.
- At 3:30 PM IST: Shut down the AI and calculate daily End-of-Day P&L.

2. **Continuous Learning:** Every weekend, write a script that takes the new data from the past week and retrains the AI (fine-tuning). This is how the system adapts to changing market regimes (e.g., shifting from a bull market to a sideways market).

---

## Phase 5: The Review Protocol (End of Month 1)

After 1 month, you will have a comprehensive database of trades. Reviewing the system isn't just about looking at the final balance. You must analyze the following metrics:

1. **Maximum Drawdown:** Did the ₹1 Lakh ever drop to ₹90,000? A drawdown of over 10% on a swing-trading algorithm is a red flag indicating poor risk management.
2. **Win Rate vs. Risk/Reward:** An AI with a 40% win rate is highly profitable if its average winning trade makes ₹2,000 and its average losing trade only loses ₹500.
3. **Overfitting Check:** Compare the paper trading results with the historical backtest. If the AI made 10% a month in the backtest but lost 2% in live paper trading, the model is overfitted (it memorized the past instead of learning patterns). You will need to increase the dropout rate in your neural network or adjust the reward function.
