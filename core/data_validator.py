"""
Data Validator
==============
Validates every candle and tick before it reaches the strategy.
Bad data produces worse outcomes than no data; reject silently.

Checks
------
Candle:
  - All OHLC values > 0
  - high >= open, high >= close, high >= low
  - low  <= open, low  <= close
  - open, close within [low, high]
  - volume >= 0
  - timestamp not in the future
  - No NaN / None values

Tick:
  - LTP > 0
  - timestamp reasonable (not future, not older than 5 minutes)
  - bid <= ask (when both > 0)
  - volume >= 0

Usage
-----
    from core.data_validator import validate_candle, validate_tick

    if not validate_candle(candle):
        logger.warning("Invalid candle, skipping")
        return

    if not validate_tick(tick):
        return
"""

import math
import time
from datetime import datetime, timezone
from typing import Optional

from core.ohlc_aggregator import Candle, Tick
from core.logger import get_logger

logger = get_logger("data_validator")

# Candles older than this (in seconds) relative to now are suspicious
MAX_CANDLE_AGE_SECONDS = 7 * 24 * 3600   # 7 days (historical warm-up is OK)
# Ticks older than this are stale
MAX_TICK_AGE_SECONDS = 300               # 5 minutes
# Maximum plausible single-candle move (as % of price) — protects against bad feeds
MAX_CANDLE_MOVE_PCT = 20.0


def validate_candle(candle: Optional[Candle], *, log: bool = True) -> bool:
    """
    Full integrity check for a completed OHLC candle.
    Returns True if valid, False otherwise.
    """
    if candle is None:
        if log:
            logger.warning("Validator: candle is None")
        return False

    tag = f"[{candle.symbol} {candle.timestamp}]"

    # --- None / NaN checks ---
    for field_name in ("open", "high", "low", "close"):
        val = getattr(candle, field_name, None)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            if log:
                logger.warning(f"Validator: {tag} {field_name} is NaN/None")
            return False

    o, h, l, c = candle.open, candle.high, candle.low, candle.close

    # --- Positive prices ---
    if o <= 0 or h <= 0 or l <= 0 or c <= 0:
        if log:
            logger.warning(f"Validator: {tag} non-positive price O={o} H={h} L={l} C={c}")
        return False

    # --- OHLC ordering ---
    if h < l:
        if log:
            logger.warning(f"Validator: {tag} high={h} < low={l}")
        return False

    if o > h or o < l:
        if log:
            logger.warning(f"Validator: {tag} open={o} outside [low={l}, high={h}]")
        return False

    if c > h or c < l:
        if log:
            logger.warning(f"Validator: {tag} close={c} outside [low={l}, high={h}]")
        return False

    # --- Volume ---
    if candle.volume < 0:
        if log:
            logger.warning(f"Validator: {tag} negative volume={candle.volume}")
        return False

    # --- Timestamp not in the future ---
    now_ts = datetime.now(tz=timezone.utc)
    try:
        candle_ts = candle.timestamp
        if candle_ts.tzinfo is None:
            candle_ts = candle_ts.replace(tzinfo=timezone.utc)
        if candle_ts > now_ts:
            if log:
                logger.warning(f"Validator: {tag} candle timestamp is in the future")
            return False
    except Exception:
        pass  # Timestamp checks are best-effort

    # --- Extreme move filter ---
    if l > 0:
        move_pct = (h - l) / l * 100.0
        if move_pct > MAX_CANDLE_MOVE_PCT:
            if log:
                logger.warning(
                    f"Validator: {tag} extreme candle range {move_pct:.1f}% "
                    f"(threshold={MAX_CANDLE_MOVE_PCT}%). Likely bad tick data."
                )
            return False

    return True


def validate_tick(tick: Optional[Tick], *, log: bool = True) -> bool:
    """
    Integrity check for a raw tick.
    Returns True if valid, False otherwise.
    """
    if tick is None:
        if log:
            logger.warning("Validator: tick is None")
        return False

    # --- Positive LTP ---
    if tick.ltp <= 0 or math.isnan(tick.ltp):
        if log:
            logger.warning(f"Validator: {tick.symbol} invalid LTP={tick.ltp}")
        return False

    # --- Timestamp ---
    now_epoch = time.time()
    if tick.timestamp > now_epoch + 5:
        if log:
            logger.warning(f"Validator: {tick.symbol} tick timestamp in the future")
        return False

    if now_epoch - tick.timestamp > MAX_TICK_AGE_SECONDS:
        if log:
            logger.warning(
                f"Validator: {tick.symbol} stale tick "
                f"(age={(now_epoch - tick.timestamp):.0f}s)"
            )
        return False

    # --- Volume ---
    if tick.volume < 0:
        if log:
            logger.warning(f"Validator: {tick.symbol} negative volume={tick.volume}")
        return False

    # --- Bid/ask spread sanity ---
    if tick.bid > 0 and tick.ask > 0:
        if tick.bid > tick.ask:
            if log:
                logger.warning(
                    f"Validator: {tick.symbol} bid={tick.bid} > ask={tick.ask}"
                )
            return False

    return True


class ValidationStats:
    """Lightweight counter for monitoring validation rejection rates."""

    def __init__(self):
        self.candles_accepted = 0
        self.candles_rejected = 0
        self.ticks_accepted = 0
        self.ticks_rejected = 0

    def check_candle(self, candle: Optional[Candle]) -> bool:
        if validate_candle(candle):
            self.candles_accepted += 1
            return True
        self.candles_rejected += 1
        return False

    def check_tick(self, tick: Optional[Tick]) -> bool:
        if validate_tick(tick):
            self.ticks_accepted += 1
            return True
        self.ticks_rejected += 1
        return False

    @property
    def candle_rejection_rate(self) -> float:
        total = self.candles_accepted + self.candles_rejected
        return self.candles_rejected / total if total else 0.0

    @property
    def tick_rejection_rate(self) -> float:
        total = self.ticks_accepted + self.ticks_rejected
        return self.ticks_rejected / total if total else 0.0

    def summary(self) -> dict:
        return {
            "candles_accepted": self.candles_accepted,
            "candles_rejected": self.candles_rejected,
            "candle_rejection_rate_pct": round(self.candle_rejection_rate * 100, 2),
            "ticks_accepted": self.ticks_accepted,
            "ticks_rejected": self.ticks_rejected,
            "tick_rejection_rate_pct": round(self.tick_rejection_rate * 100, 2),
        }
