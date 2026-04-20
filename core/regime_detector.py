"""
Regime Detector
===============
Classifies the current market into a regime so the orchestrator can
choose the most appropriate strategy.

Regimes
-------
TRENDING   — directional momentum, breakout strategies work
SIDEWAYS   — mean-reverting, range-bound, avoid breakouts
VOLATILE   — extreme ATR relative to historical, reduce size / pause
UNKNOWN    — insufficient data (startup)

Detection methods
-----------------
1. EMA spread: |EMA10 - EMA30| / price > threshold → TRENDING
2. ADX (simplified via EMA of True Range directional movement)
3. ATR percentile: if current ATR > 90th percentile of last 20 days → VOLATILE

The detector is stateless across restarts (recalculates from candle buffer).

Usage
-----
    detector = RegimeDetector(config)

    # Feed a candle (call after each completed candle)
    regime = detector.update(candle)

    if regime == Regime.TRENDING:
        signal = breakout_strategy.update(candle)
    elif regime == Regime.SIDEWAYS:
        signal = mean_reversion_strategy.update(candle)
    elif regime == Regime.VOLATILE:
        # Reduce or skip
        pass
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional

import numpy as np

from core.ohlc_aggregator import Candle
from core.logger import get_logger

logger = get_logger("regime_detector")


class Regime(str, Enum):
    TRENDING  = "TRENDING"
    SIDEWAYS  = "SIDEWAYS"
    VOLATILE  = "VOLATILE"
    UNKNOWN   = "UNKNOWN"


@dataclass
class RegimeState:
    regime: Regime
    ema_fast: float
    ema_slow: float
    atr: float
    atr_pct: float       # ATR as % of price
    spread_pct: float    # |EMA_fast - EMA_slow| / price


class RegimeDetector:
    """
    Maintains a rolling candle buffer and classifies market regime on
    every completed candle.
    """

    def __init__(self, config: dict = None):
        cfg = (config or {}).get("regime", {})
        self._ema_fast_period: int  = int(cfg.get("ema_fast_period", 10))
        self._ema_slow_period: int  = int(cfg.get("ema_slow_period", 30))
        self._atr_period: int       = int(cfg.get("atr_period", 14))
        self._atr_history_len: int  = int(cfg.get("atr_history_len", 20 * 375))  # ~20 days at 1-min
        # Thresholds (tuned for Indian index options)
        self._trend_threshold: float  = float(cfg.get("trend_threshold", 0.002))   # 0.2%
        self._volatile_threshold: float = float(cfg.get("volatile_threshold", 0.005))  # 0.5%
        self._min_candles: int = self._ema_slow_period + 5

        self._buffer: Deque[Candle] = deque(maxlen=self._atr_history_len)
        self._atr_history: Deque[float] = deque(maxlen=20 * 375)
        self._current_regime: Regime = Regime.UNKNOWN
        self._last_state: Optional[RegimeState] = None

    def update(self, candle: Candle) -> Regime:
        """
        Ingest a new completed candle and return the current regime.
        Call once per completed 1-minute candle.
        """
        self._buffer.append(candle)

        if len(self._buffer) < self._min_candles:
            return Regime.UNKNOWN

        closes = np.array([c.close for c in self._buffer])
        highs  = np.array([c.high  for c in self._buffer])
        lows   = np.array([c.low   for c in self._buffer])

        ema_fast = self._ema(closes, self._ema_fast_period)
        ema_slow = self._ema(closes, self._ema_slow_period)
        atr      = self._atr(highs, lows, closes, self._atr_period)

        price = closes[-1]
        if price <= 0:
            return self._current_regime

        spread_pct = abs(ema_fast - ema_slow) / price
        atr_pct    = atr / price

        # Update ATR history for percentile calculation
        self._atr_history.append(atr)

        # --- Classify ---
        new_regime = self._classify(spread_pct, atr_pct)

        if new_regime != self._current_regime:
            logger.info(
                f"Regime change: {self._current_regime} → {new_regime} "
                f"| spread={spread_pct*100:.3f}% "
                f"| ATR={atr:.1f} ({atr_pct*100:.3f}%)"
            )
            self._current_regime = new_regime

        self._last_state = RegimeState(
            regime=new_regime,
            ema_fast=round(ema_fast, 2),
            ema_slow=round(ema_slow, 2),
            atr=round(atr, 2),
            atr_pct=round(atr_pct * 100, 3),
            spread_pct=round(spread_pct * 100, 3),
        )
        return new_regime

    def _classify(self, spread_pct: float, atr_pct: float) -> Regime:
        # Check volatile first (takes precedence)
        atr_arr = np.array(list(self._atr_history))
        if len(atr_arr) >= 20:
            p90 = float(np.percentile(atr_arr, 90))
            current_atr = atr_arr[-1]
            if current_atr > p90 and atr_pct > self._volatile_threshold:
                return Regime.VOLATILE

        if spread_pct >= self._trend_threshold:
            return Regime.TRENDING
        return Regime.SIDEWAYS

    @property
    def current_regime(self) -> Regime:
        return self._current_regime

    @property
    def state(self) -> Optional[RegimeState]:
        return self._last_state

    def reset(self):
        """Call at start of each trading day to avoid stale data influencing regime."""
        self._buffer.clear()
        self._current_regime = Regime.UNKNOWN
        self._last_state = None
        logger.debug("RegimeDetector: daily reset.")

    # ------------------------------------------------------------------
    # Indicators
    # ------------------------------------------------------------------

    @staticmethod
    def _ema(data: np.ndarray, period: int) -> float:
        if len(data) < period:
            return float(data[-1])
        k = 2.0 / (period + 1)
        ema = float(np.mean(data[:period]))
        for price in data[period:]:
            ema = price * k + ema * (1 - k)
        return ema

    @staticmethod
    def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> float:
        if len(closes) < 2:
            return 0.0
        tr = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(
                np.abs(highs[1:] - closes[:-1]),
                np.abs(lows[1:] - closes[:-1]),
            )
        )
        n = min(period, len(tr))
        return float(np.mean(tr[-n:]))
