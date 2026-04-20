"""
Trading Scheduler
- Starts engine at 09:10 IST
- Stops equity trading at 15:30 IST
- Handles holidays (simple weekday check; extend with NSE holiday list)
- Timezone-aware using pytz
"""

import asyncio
from datetime import datetime, time, timedelta, date
from typing import Optional

import pytz

from core.logger import get_logger

logger = get_logger("scheduler")

IST = pytz.timezone("Asia/Kolkata")

# NSE/BSE market hours (IST)
EQUITY_START   = time(9, 10, 0)   # 09:10 - start algo (pre-market buffer)
EQUITY_STOP    = time(15, 30, 0)  # 15:30 - square off
PRE_OPEN_START = time(9,  0, 0)   # 09:00 - connect & warm up
FORCE_STOP     = time(15, 25, 0)  # 15:25 - hard stop signals

# NSE holidays 2024-2025 (abbreviated; update annually or fetch from API)
NSE_HOLIDAYS = {
    date(2025, 1, 26),  # Republic Day
    date(2025, 3, 17),  # Holi
    date(2025, 4, 14),  # Dr. Ambedkar Jayanti / Ram Navami
    date(2025, 4, 18),  # Good Friday
    date(2025, 8, 15),  # Independence Day
    date(2025, 10, 2),  # Gandhi Jayanti
    date(2025, 10, 24), # Diwali Laxmi Pujan
    date(2025, 11, 5),  # Diwali Balipratipada
    date(2025, 12, 25), # Christmas
    date(2026, 1, 26),  # Republic Day 2026
    date(2026, 3, 6),   # Maha Shivaratri
    date(2026, 4, 3),   # Good Friday
}


def now_ist() -> datetime:
    return datetime.now(IST)


def is_trading_day(dt: Optional[datetime] = None) -> bool:
    if dt is None:
        dt = now_ist()
    d = dt.date()
    if d.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    if d in NSE_HOLIDAYS:
        return False
    return True


def seconds_until(target_time: time, ref: Optional[datetime] = None) -> float:
    """Seconds from now (IST) until next occurrence of target_time IST."""
    if ref is None:
        ref = now_ist()
    today_target = IST.localize(
        datetime(ref.year, ref.month, ref.day,
                 target_time.hour, target_time.minute, target_time.second)
    )
    if today_target <= ref:
        today_target += timedelta(days=1)
    return (today_target - ref).total_seconds()


def seconds_until_today(target_time: time, ref: Optional[datetime] = None) -> float:
    """
    Returns seconds until target_time today.
    Returns negative if already past.
    """
    if ref is None:
        ref = now_ist()
    today_target = IST.localize(
        datetime(ref.year, ref.month, ref.day,
                 target_time.hour, target_time.minute, target_time.second)
    )
    return (today_target - ref).total_seconds()


class TradingScheduler:
    """
    Manages the daily start/stop schedule of the trading orchestrator.

    Lifecycle per trading day:
    1. 09:00 → connect broker, fetch instruments, warm up data
    2. 09:10 → start live trading (websocket + strategy)
    3. 15:25 → send EXIT_ALL signal
    4. 15:30 → disconnect websocket, cancel pending orders
    5. Sleep until next trading day 09:00
    """

    def __init__(self, orchestrator, shutdown_event: asyncio.Event):
        self._orch = orchestrator
        self._shutdown = shutdown_event

    async def run(self):
        logger.info("TradingScheduler started.")
        while not self._shutdown.is_set():
            now = now_ist()

            if not is_trading_day(now):
                next_day_secs = self._seconds_to_next_trading_day(now)
                logger.info(
                    f"Not a trading day ({now.strftime('%A %Y-%m-%d')}). "
                    f"Sleeping {next_day_secs/3600:.1f}h until next trading day."
                )
                await self._interruptible_sleep(next_day_secs)
                continue

            market_open_today = seconds_until_today(PRE_OPEN_START, now)

            if market_open_today > 0:
                logger.info(
                    f"Market opens in {market_open_today/60:.1f} min. "
                    f"Sleeping until {PRE_OPEN_START.strftime('%H:%M')} IST."
                )
                await self._interruptible_sleep(market_open_today)
                if self._shutdown.is_set():
                    break

            # Check if we've already passed today's stop time
            stop_secs = seconds_until_today(EQUITY_STOP, now_ist())
            if stop_secs < 0:
                logger.info("Past market close for today. Sleeping until tomorrow.")
                await self._interruptible_sleep(self._seconds_to_next_trading_day(now_ist()))
                continue

            # --- Pre-open: connect and warm up ---
            logger.info("=== PRE-OPEN: Connecting broker and loading historical data ===")
            try:
                await self._orch.pre_open()
            except Exception as e:
                logger.error(f"Pre-open failed: {e}. Retrying in 60s.")
                await self._interruptible_sleep(60)
                continue

            # Wait until trading start
            start_secs = seconds_until_today(EQUITY_START, now_ist())
            if start_secs > 0:
                logger.info(f"Waiting {start_secs:.0f}s until {EQUITY_START.strftime('%H:%M')} IST to start trading.")
                await self._interruptible_sleep(start_secs)
                if self._shutdown.is_set():
                    break

            # --- Live trading ---
            logger.info("=== MARKET OPEN: Starting live trading ===")
            trading_stop_event = asyncio.Event()

            trading_task = asyncio.create_task(
                self._orch.run(trading_stop_event)
            )

            # Schedule force-stop at 15:25 (emit exit signals)
            force_secs = seconds_until_today(FORCE_STOP, now_ist())
            if force_secs > 0:
                asyncio.create_task(
                    self._scheduled_force_stop(force_secs, trading_stop_event)
                )

            # Schedule hard stop at 15:30
            hard_secs = seconds_until_today(EQUITY_STOP, now_ist())
            if hard_secs > 0:
                asyncio.create_task(
                    self._scheduled_hard_stop(hard_secs, trading_stop_event)
                )

            # Wait for trading to finish or shutdown
            await asyncio.wait(
                [trading_task, asyncio.create_task(self._shutdown.wait())],
                return_when=asyncio.FIRST_COMPLETED,
            )

            if not trading_task.done():
                trading_stop_event.set()
                try:
                    await asyncio.wait_for(trading_task, timeout=30)
                except asyncio.TimeoutError:
                    trading_task.cancel()

            if self._shutdown.is_set():
                break

            # --- Post close ---
            logger.info("=== MARKET CLOSED: Post-close cleanup ===")
            await self._orch.post_close()

            # Sleep until next trading day
            next_day_secs = self._seconds_to_next_trading_day(now_ist())
            logger.info(f"Sleeping {next_day_secs/3600:.1f}h until next trading day.")
            await self._interruptible_sleep(next_day_secs)

        logger.info("TradingScheduler stopped.")

    async def _scheduled_force_stop(self, delay: float, stop_event: asyncio.Event):
        await asyncio.sleep(delay)
        if not stop_event.is_set():
            logger.warning("15:25 IST - Sending EXIT_ALL signal before market close.")
            await self._orch.force_exit()

    async def _scheduled_hard_stop(self, delay: float, stop_event: asyncio.Event):
        await asyncio.sleep(delay)
        logger.warning("15:30 IST - Hard stop: setting stop event.")
        stop_event.set()

    async def _interruptible_sleep(self, seconds: float):
        """Sleep that wakes up immediately if shutdown event fires."""
        try:
            await asyncio.wait_for(self._shutdown.wait(), timeout=max(0, seconds))
        except asyncio.TimeoutError:
            pass

    def _seconds_to_next_trading_day(self, ref: datetime) -> float:
        """Find next trading day and return seconds until 09:00 IST that day."""
        candidate = (ref + timedelta(days=1)).date()
        for _ in range(14):  # Search up to 2 weeks
            if candidate.weekday() < 5 and candidate not in NSE_HOLIDAYS:
                target_dt = IST.localize(
                    datetime(candidate.year, candidate.month, candidate.day,
                             PRE_OPEN_START.hour, PRE_OPEN_START.minute)
                )
                return max(0, (target_dt - ref).total_seconds())
            candidate += timedelta(days=1)
        return 86400  # Fallback: 24h
