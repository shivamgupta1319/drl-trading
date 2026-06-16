"""
SQLite persistence layer for OHLCV data, features, trades, and P&L.
"""

import sqlite3
import logging
from datetime import datetime
from contextlib import contextmanager

import pandas as pd

from config.settings import DB_PATH

logger = logging.getLogger(__name__)


@contextmanager
def get_connection():
    """Context manager for SQLite connections."""
    conn = sqlite3.connect(str(DB_PATH), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all database tables if they don't exist."""
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS ohlcv (
                datetime TEXT NOT NULL,
                ticker TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                PRIMARY KEY (datetime, ticker)
            );

            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                requested_price REAL NOT NULL,
                fill_price REAL NOT NULL,
                fees REAL NOT NULL,
                net_cost REAL NOT NULL,
                portfolio_value REAL,
                cash_balance REAL,
                session TEXT
            );

            CREATE TABLE IF NOT EXISTS daily_pnl (
                date TEXT NOT NULL,
                session TEXT,
                starting_value REAL,
                ending_value REAL,
                realized_pnl REAL,
                unrealized_pnl REAL,
                total_trades INTEGER,
                PRIMARY KEY (date, session)
            );

            CREATE TABLE IF NOT EXISTS model_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                algorithm TEXT NOT NULL,
                trained_at TEXT NOT NULL,
                total_timesteps INTEGER,
                train_sharpe REAL,
                val_sharpe REAL,
                test_sharpe REAL,
                model_path TEXT,
                notes TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_ohlcv_ticker ON ohlcv(ticker);
            CREATE INDEX IF NOT EXISTS idx_trades_ticker ON trades(ticker);
            CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp);
        """)
    logger.info(f"Database initialized at {DB_PATH}")


def save_ohlcv(df: pd.DataFrame, ticker: str) -> int:
    """Save OHLCV data to database with upsert logic."""
    if df.empty:
        return 0

    records = []
    for idx, row in df.iterrows():
        dt = idx.isoformat() if hasattr(idx, 'isoformat') else str(idx)
        records.append((dt, ticker, row["open"], row["high"],
                        row["low"], row["close"], row["volume"]))

    with get_connection() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO ohlcv
               (datetime, ticker, open, high, low, close, volume)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            records,
        )

    logger.info(f"Saved {len(records)} OHLCV rows for {ticker}")
    return len(records)


def load_ohlcv(ticker: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Load OHLCV data from database."""
    query = "SELECT * FROM ohlcv WHERE ticker = ?"
    params = [ticker]

    if start:
        query += " AND datetime >= ?"
        params.append(start)
    if end:
        query += " AND datetime <= ?"
        params.append(end)

    query += " ORDER BY datetime"

    with get_connection() as conn:
        df = pd.read_sql_query(query, conn, params=params, parse_dates=["datetime"])

    if not df.empty:
        df = df.set_index("datetime")

    return df


def save_trade(trade_dict: dict) -> None:
    """Save a single trade record."""
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO trades
               (timestamp, ticker, side, quantity, requested_price,
                fill_price, fees, net_cost, portfolio_value, cash_balance, session)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                trade_dict["timestamp"],
                trade_dict["ticker"],
                trade_dict["side"],
                trade_dict["quantity"],
                trade_dict["requested_price"],
                trade_dict["fill_price"],
                trade_dict["fees"],
                trade_dict["net_cost"],
                trade_dict.get("portfolio_value"),
                trade_dict.get("cash_balance"),
                trade_dict.get("session"),
            ),
        )


def save_daily_pnl(pnl_dict: dict) -> None:
    """Save daily P&L record."""
    with get_connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO daily_pnl
               (date, session, starting_value, ending_value,
                realized_pnl, unrealized_pnl, total_trades)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                pnl_dict["date"],
                pnl_dict.get("session"),
                pnl_dict["starting_value"],
                pnl_dict["ending_value"],
                pnl_dict["realized_pnl"],
                pnl_dict["unrealized_pnl"],
                pnl_dict["total_trades"],
            ),
        )


def load_trades(session: str | None = None) -> pd.DataFrame:
    """Load trade history from database."""
    query = "SELECT * FROM trades"
    params = []
    if session:
        query += " WHERE session = ?"
        params.append(session)
    query += " ORDER BY timestamp"

    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


def load_daily_pnl(session: str | None = None) -> pd.DataFrame:
    """Load daily P&L records."""
    query = "SELECT * FROM daily_pnl"
    params = []
    if session:
        query += " WHERE session = ?"
        params.append(session)
    query += " ORDER BY date"

    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


# Auto-initialize on import
init_db()
