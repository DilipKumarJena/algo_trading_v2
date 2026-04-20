"""
Historical Data Loader
- Fetches OHLC history from broker API (with fallback to file cache)
- Stores in Parquet (columnar, efficient)
- Provides chunked / lazy reader for large date ranges (10+ years)
- Automatic rate-limit–aware fetch with retry
"""

import asyncio
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import AsyncIterator, Iterator, List, Optional, Tuple

import pandas as pd

from core.logger import get_logger

logger = get_logger("historical_loader")

HIST_DIR = Path("data/historical")
HIST_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Parquet cache helpers
# ---------------------------------------------------------------------------

def _cache_path(symbol: str, year: int, month: int) -> Path:
    safe = symbol.replace(":", "_").replace("/", "_")
    return HIST_DIR / safe / f"{year:04d}" / f"{month:02d}.parquet"


def _is_cached(symbol: str, year: int, month: int) -> bool:
    return _cache_path(symbol, year, month).exists()


def _save_chunk(df: pd.DataFrame, symbol: str, year: int, month: int):
    path = _cache_path(symbol, year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.debug(f"Saved {len(df)} rows → {path}")


def _load_chunk(symbol: str, year: int, month: int) -> Optional[pd.DataFrame]:
    path = _cache_path(symbol, year, month)
    if not path.exists():
        return None
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Month iterator
# ---------------------------------------------------------------------------

def _month_range(start: date, end: date) -> Iterator[Tuple[int, int]]:
    """Yields (year, month) tuples between start and end inclusive."""
    cur = date(start.year, start.month, 1)
    end_ym = (end.year, end.month)
    while (cur.year, cur.month) <= end_ym:
        yield cur.year, cur.month
        # Advance one month
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)


# ---------------------------------------------------------------------------
# HistoricalLoader
# ---------------------------------------------------------------------------

class HistoricalLoader:
    """
    Manages historical OHLC data fetch + caching.

    Usage:
        loader = HistoricalLoader(broker_adapter)
        df = await loader.load("NSE:NIFTY 50", date(2020,1,1), date.today())
        # or lazily:
        async for chunk in loader.load_lazy("NSE:NIFTY 50", date(2010,1,1), date.today()):
            process(chunk)
    """

    RATE_LIMIT_DELAY = 0.35  # seconds between API calls (conservative)

    def __init__(self, broker_adapter, interval: str = "minute"):
        self._broker = broker_adapter
        self._interval = interval  # "minute", "day", etc.

    async def load(
        self,
        symbol: str,
        start: date,
        end: date,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Load full range. May be large - use load_lazy for multi-year queries.
        """
        frames: List[pd.DataFrame] = []
        async for chunk in self.load_lazy(symbol, start, end, force_refresh):
            frames.append(chunk)
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        df.sort_values("timestamp", inplace=True)
        df.drop_duplicates(subset=["timestamp"], inplace=True)
        return df.reset_index(drop=True)

    async def load_lazy(
        self,
        symbol: str,
        start: date,
        end: date,
        force_refresh: bool = False,
    ) -> AsyncIterator[pd.DataFrame]:
        """
        Yields monthly DataFrames. Fetches from API only when not cached.
        This is the memory-efficient path for 10+ year queries.
        """
        for year, month in _month_range(start, end):
            if not force_refresh and _is_cached(symbol, year, month):
                chunk = _load_chunk(symbol, year, month)
                if chunk is not None and not chunk.empty:
                    # Trim to requested date range
                    chunk = _trim(chunk, start, end)
                    if not chunk.empty:
                        yield chunk
                continue

            # Need to fetch from API
            chunk_start = date(year, month, 1)
            # Last day of month
            if month == 12:
                chunk_end = date(year + 1, 1, 1) - timedelta(days=1)
            else:
                chunk_end = date(year, month + 1, 1) - timedelta(days=1)
            chunk_end = min(chunk_end, end)

            logger.info(f"Fetching history: {symbol} {chunk_start} → {chunk_end}")

            chunk = await self._fetch_with_retry(symbol, chunk_start, chunk_end)

            if chunk is not None and not chunk.empty:
                _save_chunk(chunk, symbol, year, month)
                chunk = _trim(chunk, start, end)
                if not chunk.empty:
                    yield chunk

            # Respect rate limits
            await asyncio.sleep(self.RATE_LIMIT_DELAY)

    async def _fetch_with_retry(
        self,
        symbol: str,
        start: date,
        end: date,
        retries: int = 3,
    ) -> Optional[pd.DataFrame]:
        for attempt in range(1, retries + 1):
            try:
                df = await self._broker.fetch_historical(
                    symbol=symbol,
                    start=start,
                    end=end,
                    interval=self._interval,
                )
                if df is not None and not df.empty:
                    return df
                return pd.DataFrame()
            except Exception as e:
                wait = 2 ** attempt
                logger.warning(
                    f"History fetch failed (attempt {attempt}/{retries}) "
                    f"for {symbol} {start}→{end}: {e}. Retrying in {wait}s."
                )
                if attempt < retries:
                    await asyncio.sleep(wait)
        logger.error(f"All {retries} retries failed for {symbol} {start}→{end}.")
        return None

    def load_sync(
        self,
        symbol: str,
        start: date,
        end: date,
        chunk_months: int = 3,
    ) -> Iterator[pd.DataFrame]:
        """
        Synchronous lazy reader from already-cached Parquet files.
        Yields DataFrames in chunk_months-sized windows.
        Useful for backtest engines that run synchronously.
        """
        months = list(_month_range(start, end))
        for i in range(0, len(months), chunk_months):
            group = months[i : i + chunk_months]
            frames = []
            for year, month in group:
                chunk = _load_chunk(symbol, year, month)
                if chunk is not None:
                    frames.append(chunk)
            if frames:
                df = pd.concat(frames, ignore_index=True)
                df.sort_values("timestamp", inplace=True)
                yield _trim(df, start, end)

    def available_range(self, symbol: str) -> Tuple[Optional[date], Optional[date]]:
        """Return earliest and latest cached dates for symbol."""
        safe = symbol.replace(":", "_").replace("/", "_")
        base = HIST_DIR / safe
        if not base.exists():
            return None, None
        files = sorted(base.rglob("*.parquet"))
        if not files:
            return None, None
        # File names: data/historical/<symbol>/<year>/<month>.parquet
        def _date_from_path(p: Path) -> Optional[date]:
            try:
                month = int(p.stem)
                year = int(p.parent.name)
                return date(year, month, 1)
            except Exception:
                return None
        dates = [_date_from_path(f) for f in files]
        dates = [d for d in dates if d]
        if not dates:
            return None, None
        return min(dates), max(dates)


def _trim(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Trim DataFrame to [start, end] date range."""
    if "timestamp" not in df.columns:
        return df
    ts = pd.to_datetime(df["timestamp"])
    mask = (ts.dt.date >= start) & (ts.dt.date <= end)
    return df[mask].copy()


# ---------------------------------------------------------------------------
# Convenience: standardise column names across broker responses
# ---------------------------------------------------------------------------

COLUMN_MAP = {
    # Zerodha
    "date": "timestamp", "open": "open", "high": "high",
    "low": "low", "close": "close", "volume": "volume",
    # Angel One
    "time": "timestamp",
    # Fyers
    "t": "timestamp", "o": "open", "h": "high", "l": "low",
    "c": "close", "v": "volume",
}


def normalise_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Rename broker-specific column names to canonical names."""
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["timestamp", "open", "high", "low", "close"], inplace=True)
    return df
