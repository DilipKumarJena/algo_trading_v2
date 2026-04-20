"""
Strategy Engine
- Input: historical OHLC + live 1-min candle stream
- Output: BUY_CE / BUY_PE / HOLD signals

Strategy: Volatility Breakout with Trend Filter
- Uses EMA 9 / EMA 21 for trend direction
- Uses ATR-based breakout bands (or ± configured range)
- Detects breakout above/below range from first candle of day
- Emits signal once per session (idempotency)
"""

import asyncio
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from enum import Enum
from typing import Callable, Deque, List, Optional
from collections import deque

import numpy as np
import pandas as pd

from core.logger import get_logger, log_signal
from core.ohlc_aggregator import Candle

logger = get_logger("strategy")


class Signal(str, Enum):
    BUY_CE = "BUY_CE"
    BUY_PE = "BUY_PE"
    HOLD = "HOLD"
    EXIT_ALL = "EXIT_ALL"


@dataclass
class StrategySignal:
    signal: Signal
    timestamp: datetime
    underlying: str
    ltp: float
    reason: str
    strength: float = 1.0    # 0.0 – 1.0, used for position sizing
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BreakoutStrategy:
    """
    Core strategy logic.

    Rules:
    1. At market open (09:15), record the opening range (first N candles).
    2. If price closes above opening_high + breakout_buffer → BUY_CE
    3. If price closes below opening_low - breakout_buffer → BUY_PE
    4. Trend filter: EMA9 > EMA21 confirms CE; EMA9 < EMA21 confirms PE.
    5. Signal fires only once per day per direction.
    6. Stop: if candle closes back through the range, emit EXIT_ALL.
    """

    def __init__(self, config: dict):
        self._cfg = config
        strategy_cfg = config.get("strategy", {})

        self.ema_short = strategy_cfg.get("ema_short", 9)
        self.ema_long = strategy_cfg.get("ema_long", 21)
        self.atr_period = strategy_cfg.get("atr_period", 14)
        self.opening_range_candles = strategy_cfg.get("opening_range_candles", 15)  # first 15 mins
        self.breakout_buffer = strategy_cfg.get("breakout_buffer", 0)               # 0 = use ATR
        self.atr_multiplier = strategy_cfg.get("atr_multiplier", 0.5)
        self.min_candles_required = max(self.ema_long + 5, 50)

        # State (resets daily)
        self._candle_buffer: Deque[Candle] = deque(maxlen=500)
        self._opening_high: Optional[float] = None
        self._opening_low: Optional[float] = None
        self._opening_range_done: bool = False
        self._ce_signal_fired: bool = False
        self._pe_signal_fired: bool = False
        self._last_signal_date: Optional[date] = None
        self._in_position: bool = False
        self._position_side: Optional[str] = None

        self._subscribers: List[Callable[[StrategySignal], None]] = []

    def subscribe(self, callback: Callable[[StrategySignal], None]):
        """Register callback to receive signals."""
        self._subscribers.append(callback)

    async def on_candle(self, candle: Candle):
        """Called for every completed 1-minute candle."""
        today = candle.timestamp.date()

        # Daily state reset
        if self._last_signal_date != today:
            self._reset_daily_state()
            self._last_signal_date = today
            logger.info(f"Strategy: daily state reset for {today}")

        self._candle_buffer.append(candle)

        # Build opening range from first N candles
        if not self._opening_range_done:
            self._update_opening_range(candle)
            return

        # Need enough candles for indicators
        if len(self._candle_buffer) < self.min_candles_required:
            return

        # Compute indicators
        closes = np.array([c.close for c in self._candle_buffer])
        highs = np.array([c.high for c in self._candle_buffer])
        lows = np.array([c.low for c in self._candle_buffer])

        ema_s = self._ema(closes, self.ema_short)
        ema_l = self._ema(closes, self.ema_long)
        atr = self._atr(highs, lows, closes, self.atr_period)

        current_close = candle.close
        buf = self._breakout_buffer(atr)

        bullish_trend = ema_s > ema_l
        bearish_trend = ema_s < ema_l

        upper_band = self._opening_high + buf
        lower_band = self._opening_low - buf

        logger.debug(
            f"[{candle.timestamp}] C={current_close:.1f} "
            f"EMA9={ema_s:.1f} EMA21={ema_l:.1f} ATR={atr:.1f} "
            f"Upper={upper_band:.1f} Lower={lower_band:.1f}"
        )

        # --- BUY CE signal ---
        if (
            not self._ce_signal_fired
            and not self._in_position
            and current_close > upper_band
            and bullish_trend
        ):
            signal = StrategySignal(
                signal=Signal.BUY_CE,
                timestamp=candle.timestamp,
                underlying=candle.symbol,
                ltp=current_close,
                reason=f"Breakout above {upper_band:.1f} (OR_HIGH={self._opening_high:.1f} + buf={buf:.1f}), EMA9>{ema_l:.1f}",
                strength=self._compute_strength(current_close, upper_band, atr),
            )
            self._ce_signal_fired = True
            self._in_position = True
            self._position_side = "CE"
            await self._emit(signal)

        # --- BUY PE signal ---
        elif (
            not self._pe_signal_fired
            and not self._in_position
            and current_close < lower_band
            and bearish_trend
        ):
            signal = StrategySignal(
                signal=Signal.BUY_PE,
                timestamp=candle.timestamp,
                underlying=candle.symbol,
                ltp=current_close,
                reason=f"Breakdown below {lower_band:.1f} (OR_LOW={self._opening_low:.1f} - buf={buf:.1f}), EMA9<{ema_l:.1f}",
                strength=self._compute_strength(lower_band, current_close, atr),
            )
            self._pe_signal_fired = True
            self._in_position = True
            self._position_side = "PE"
            await self._emit(signal)

        # --- EXIT signal (price returns into range) ---
        elif self._in_position:
            if (
                self._position_side == "CE"
                and current_close < self._opening_high  # back inside range
            ):
                signal = StrategySignal(
                    signal=Signal.EXIT_ALL,
                    timestamp=candle.timestamp,
                    underlying=candle.symbol,
                    ltp=current_close,
                    reason=f"CE exit: price {current_close:.1f} re-entered opening range",
                )
                self._in_position = False
                self._position_side = None
                await self._emit(signal)

            elif (
                self._position_side == "PE"
                and current_close > self._opening_low  # back inside range
            ):
                signal = StrategySignal(
                    signal=Signal.EXIT_ALL,
                    timestamp=candle.timestamp,
                    underlying=candle.symbol,
                    ltp=current_close,
                    reason=f"PE exit: price {current_close:.1f} re-entered opening range",
                )
                self._in_position = False
                self._position_side = None
                await self._emit(signal)

    def on_historical_data(self, df: pd.DataFrame):
        """
        Pre-load historical candles into buffer (for warm-start).
        Call before starting live feed.
        """
        if df.empty:
            return
        # Only take last N rows to avoid memory bloat
        tail = df.tail(self.min_candles_required + 10)
        for _, row in tail.iterrows():
            candle = Candle(
                symbol=row.get("symbol", ""),
                timestamp=pd.to_datetime(row["timestamp"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=int(row.get("volume", 0)),
                oi=int(row.get("oi", 0)),
                is_complete=True,
            )
            self._candle_buffer.append(candle)
        logger.info(f"Strategy pre-loaded {len(tail)} historical candles.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_opening_range(self, candle: Candle):
        """Accumulate opening range over first N candles."""
        candle_minute = candle.timestamp.time()
        market_open = time(3, 45)  # 09:15 IST = 03:45 UTC

        # Count candles from 09:15 IST onwards
        if candle_minute >= market_open:
            if self._opening_high is None:
                self._opening_high = candle.high
                self._opening_low = candle.low
            else:
                self._opening_high = max(self._opening_high, candle.high)
                self._opening_low = min(self._opening_low, candle.low)

            # Count how many candles since 09:15
            count = sum(
                1 for c in self._candle_buffer
                if c.timestamp.time() >= market_open
            )
            if count >= self.opening_range_candles:
                self._opening_range_done = True
                logger.info(
                    f"Opening range set: HIGH={self._opening_high:.1f} "
                    f"LOW={self._opening_low:.1f} ({count} candles)"
                )

    def _breakout_buffer(self, atr: float) -> float:
        if self.breakout_buffer > 0:
            return float(self.breakout_buffer)
        return atr * self.atr_multiplier

    @staticmethod
    def _ema(data: np.ndarray, period: int) -> float:
        """Returns last EMA value."""
        if len(data) < period:
            return float(data[-1])
        k = 2.0 / (period + 1)
        ema = float(np.mean(data[:period]))
        for price in data[period:]:
            ema = price * k + ema * (1 - k)
        return ema

    @staticmethod
    def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> float:
        """Returns last ATR value."""
        if len(closes) < period + 1:
            return float(np.mean(highs[-period:] - lows[-period:]))
        tr = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(
                np.abs(highs[1:] - closes[:-1]),
                np.abs(lows[1:] - closes[:-1]),
            )
        )
        atr = float(np.mean(tr[-period:]))
        return atr

    @staticmethod
    def _compute_strength(close: float, band: float, atr: float) -> float:
        """Signal strength: how far beyond the band, normalised by ATR."""
        if atr <= 0:
            return 1.0
        raw = abs(close - band) / atr
        return min(1.0, raw)

    def _reset_daily_state(self):
        self._opening_high = None
        self._opening_low = None
        self._opening_range_done = False
        self._ce_signal_fired = False
        self._pe_signal_fired = False
        self._in_position = False
        self._position_side = None
        self._candle_buffer.clear()

    async def _emit(self, signal: StrategySignal):
        log_signal(
            signal.signal.value,
            underlying=signal.underlying,
            ltp=signal.ltp,
            reason=signal.reason,
            strength=round(signal.strength, 3),
            ts=signal.timestamp.isoformat(),
        )
        for cb in self._subscribers:
            try:
                if asyncio.iscoroutinefunction(cb):
                    await cb(signal)
                else:
                    cb(signal)
            except Exception as e:
                logger.error(f"Strategy subscriber error: {e}")
