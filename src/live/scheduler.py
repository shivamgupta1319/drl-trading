"""
Market hours scheduler: runs the trading loop during NSE market hours.
"""

import logging
from datetime import datetime, time

import pytz

from config.settings import (
    MARKET_OPEN_HOUR,
    MARKET_OPEN_MINUTE,
    MARKET_CLOSE_HOUR,
    MARKET_CLOSE_MINUTE,
    SQUARE_OFF_HOUR,
    SQUARE_OFF_MINUTE,
    TRADING_INTERVAL_MINUTES,
)

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

MARKET_OPEN = time(MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE)
MARKET_CLOSE = time(MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE)
SQUARE_OFF_TIME = time(SQUARE_OFF_HOUR, SQUARE_OFF_MINUTE)


def is_market_open() -> bool:
    """Check if current time is within NSE market hours."""
    now = datetime.now(IST).time()
    return MARKET_OPEN <= now <= MARKET_CLOSE


def is_trading_day() -> bool:
    """Check if today is a trading day (Mon-Fri, not a holiday)."""
    now = datetime.now(IST)
    return now.weekday() < 5  # Mon=0, Fri=4


def should_square_off() -> bool:
    """Check if it's time for forced end-of-day square-off."""
    now = datetime.now(IST).time()
    return now >= SQUARE_OFF_TIME


def time_until_market_open() -> float:
    """Seconds until market opens. Returns 0 if already open."""
    now = datetime.now(IST)
    if is_market_open():
        return 0.0

    market_open_today = now.replace(
        hour=MARKET_OPEN_HOUR,
        minute=MARKET_OPEN_MINUTE,
        second=0,
        microsecond=0,
    )

    if now.time() > MARKET_CLOSE:
        # Market already closed today, wait until tomorrow
        from datetime import timedelta
        market_open_today += timedelta(days=1)
        # Skip weekends
        while market_open_today.weekday() >= 5:
            market_open_today += timedelta(days=1)

    return (market_open_today - now).total_seconds()


def run_scheduled_loop(trading_func, warmup_func=None, teardown_func=None):
    """
    Run a trading function on schedule during market hours.

    Args:
        trading_func: Called every TRADING_INTERVAL_MINUTES during market hours.
        warmup_func: Called once at market open.
        teardown_func: Called once at market close.
    """
    import time as time_module

    logger.info("🕐 Scheduler started. Waiting for market hours...")

    while True:
        if not is_trading_day():
            logger.info("📅 Not a trading day. Sleeping until next day.")
            time_module.sleep(3600)  # Check every hour
            continue

        if not is_market_open():
            wait = time_until_market_open()
            if wait > 0:
                logger.info(f"⏳ Market opens in {wait/60:.0f} minutes")
                time_module.sleep(min(wait, 60))
                continue

        # Market is open
        if warmup_func:
            logger.info("🌅 Market opening — running warmup...")
            warmup_func()
            warmup_func = None  # Only run once

        # Trading loop
        while is_market_open():
            if should_square_off():
                logger.info("🔔 Square-off time reached!")
                break

            try:
                trading_func()
            except Exception as e:
                logger.error(f"Trading loop error: {e}", exc_info=True)

            time_module.sleep(TRADING_INTERVAL_MINUTES * 60)

        # End of day
        if teardown_func:
            logger.info("🌆 Market closed — running teardown...")
            teardown_func()

        logger.info("💤 Market closed. Sleeping until next trading day.")
        time_module.sleep(3600)
        warmup_func = None  # Reset for next day
