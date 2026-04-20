"""
OHLC Aggregator - converts raw tick stream into 1-minute OHLC candles.
Streams candles to disk (CSV or Parquet) in append mode.
Memory footprint: O(1) - only the current partial candle is held in RAM.
"""

import asyncio
import csv
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Awaitable

import pandas as pd

from core.logger import get_logger

logger = get_logger("ohlc_aggregator")


@dataclass
class Tick:
    symbol: str
    ltp: float
    volume: int
    timestamp: float  # Unix epoch seconds (float for ms precision)
    oi: int = 0
    bid: float = 0.0
    ask: float = 0.0


@dataclass
class Candle:
    symbol: str
    timestamp: datetime   # Candle open time (minute-aligned, IST)
    open: float
    high: float
    low: float
    close: float
    volume: int
    oi: int
    tick_count: int = 0
    is_complete: bool = False

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "oi": self.oi,
            "tick_count": self.tick_count,
        }


class CandleBuffer:
    """
    Tracks the current (partial) candle for one symbol.
    Thread-safe via asyncio - designed for single-writer use.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self._candle: Optional[Candle] = None
        self._minute_key: Optional[int] = None  # floor(timestamp / 60)

    def _minute_floor(self, ts: float) -> int:
        return int(ts // 60) * 60

    def ingest(self, tick: Tick) -> Optional[Candle]:
        """
        Ingest a tick. Returns a completed Candle if the minute rolled over,
        else returns None.
        """
        minute_key = self._minute_floor(tick.timestamp)
        completed_candle: Optional[Candle] = None

        if self._candle is None:
            # First tick ever
            self._candle = self._new_candle(tick, minute_key)
            self._minute_key = minute_key

        elif minute_key != self._minute_key:
            # New minute - complete previous candle
            self._candle.is_complete = True
            completed_candle = self._candle

            # Start fresh candle for this minute
            self._candle = self._new_candle(tick, minute_key)
            self._minute_key = minute_key

        else:
            # Same minute - update running candle
            self._update_candle(tick)

        return completed_candle

    def _new_candle(self, tick: Tick, minute_key: int) -> Candle:
        dt = datetime.fromtimestamp(minute_key, tz=timezone.utc)
        return Candle(
            symbol=tick.symbol,
            timestamp=dt,
            open=tick.ltp,
            high=tick.ltp,
            low=tick.ltp,
            close=tick.ltp,
            volume=tick.volume,
            oi=tick.oi,
            tick_count=1,
        )

    def _update_candle(self, tick: Tick):
        c = self._candle
        c.high = max(c.high, tick.ltp)
        c.low = min(c.low, tick.ltp)
        c.close = tick.ltp
        c.volume += tick.volume
        c.oi = tick.oi
        c.tick_count += 1

    def current_candle(self) -> Optional[Candle]:
        """Returns a snapshot of the current partial candle (not completed yet)."""
        return self._candle

    def force_close(self) -> Optional[Candle]:
        """Force-close the current candle (called at market close)."""
        if self._candle:
            self._candle.is_complete = True
            c = self._candle
            self._candle = None
            return c
        return None


class OHLCAggregator:
    """
    Top-level aggregator.
    - Maintains one CandleBuffer per symbol.
    - On each completed candle, writes to disk + notifies subscribers.
    - Storage: CSV (default) or Parquet.
    """

    def __init__(self, data_dir: str = "data/candles", storage_format: str = "csv"):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._storage_format = storage_format  # "csv" or "parquet"
        self._buffers: Dict[str, CandleBuffer] = {}
        self._subscribers: List[Callable[[Candle], Awaitable[None]]] = []
        self._csv_headers_written: set = set()
        self._lock = asyncio.Lock()

    def subscribe(self, callback: Callable[[Candle], Awaitable[None]]):
        """Register async callback called when a candle completes."""
        self._subscribers.append(callback)

    async def ingest_tick(self, tick: Tick):
        """Main entry point - called for every incoming tick."""
        async with self._lock:
            if tick.symbol not in self._buffers:
                self._buffers[tick.symbol] = CandleBuffer(tick.symbol)

            completed = self._buffers[tick.symbol].ingest(tick)

        if completed:
            await self._on_candle_complete(completed)

    async def force_close_all(self):
        """Force-close all open candles - call at market close."""
        async with self._lock:
            for symbol, buf in self._buffers.items():
                candle = buf.force_close()
                if candle:
                    await self._on_candle_complete(candle)

    async def _on_candle_complete(self, candle: Candle):
        logger.debug(
            f"Candle complete: {candle.symbol} {candle.timestamp} "
            f"O={candle.open} H={candle.high} L={candle.low} C={candle.close} V={candle.volume}"
        )
        self._write_candle(candle)
        # Notify all subscribers concurrently
        if self._subscribers:
            await asyncio.gather(
                *[cb(candle) for cb in self._subscribers],
                return_exceptions=True
            )

    def _write_candle(self, candle: Candle):
        if self._storage_format == "parquet":
            self._write_parquet(candle)
        else:
            self._write_csv(candle)

    def _csv_path(self, symbol: str, date_str: str) -> Path:
        safe = symbol.replace(":", "_").replace("/", "_")
        return self._data_dir / f"{safe}_{date_str}.csv"

    def _write_csv(self, candle: Candle):
        date_str = candle.timestamp.strftime("%Y%m%d")
        path = self._csv_path(candle.symbol, date_str)
        row = candle.to_dict()
        write_header = path not in self._csv_headers_written and not path.exists()

        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._csv_headers_written.add(path)
            writer.writerow(row)

    def _write_parquet(self, candle: Candle):
        date_str = candle.timestamp.strftime("%Y%m%d")
        safe = candle.symbol.replace(":", "_").replace("/", "_")
        path = self._data_dir / f"{safe}_{date_str}.parquet"
        df_new = pd.DataFrame([candle.to_dict()])

        if path.exists():
            df_existing = pd.read_parquet(path)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            df_combined.to_parquet(path, index=False)
        else:
            df_new.to_parquet(path, index=False)

    def get_current_candle(self, symbol: str) -> Optional[Candle]:
        """Returns the live (incomplete) candle for a symbol."""
        buf = self._buffers.get(symbol)
        return buf.current_candle() if buf else None

    def load_today_candles(self, symbol: str) -> pd.DataFrame:
        """Load all completed candles for today from disk."""
        date_str = datetime.utcnow().strftime("%Y%m%d")
        if self._storage_format == "parquet":
            safe = symbol.replace(":", "_").replace("/", "_")
            path = self._data_dir / f"{safe}_{date_str}.parquet"
            if path.exists():
                return pd.read_parquet(path)
        else:
            path = self._csv_path(symbol, date_str)
            if path.exists():
                return pd.read_csv(path, parse_dates=["timestamp"])
        return pd.DataFrame()
