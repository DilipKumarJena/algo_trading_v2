"""
Position Sizer
==============
Computes the optimal number of lots to trade based on:
  - Available capital
  - Estimated option premium
  - Strategy win rate and reward/risk ratio
  - Current market volatility (ATR)
  - Portfolio heat (existing open exposure)

Method: Fractional Kelly with volatility scaling
-------------------------------------------------
  kelly_f = win_rate - (1 - win_rate) / reward_risk
  kelly_capped = min(max(kelly_f, min_fraction), max_fraction)
  vol_scalar = reference_atr / current_atr  (normalise to typical market)
  adjusted_f = kelly_capped × vol_scalar
  capital_to_risk = total_capital × adjusted_f
  lots = floor(capital_to_risk / (premium × lot_size))

Safeguards
----------
- Never risks more than max_single_trade_pct of total capital.
- Reduces size proportionally when total open exposure > heat_threshold.
- Returns at least 1 lot (minimum position) unless capital is too low.
- All inputs are validated; returns 0 if inputs are invalid.

Usage
-----
    sizer = PositionSizer(config)

    lots = sizer.compute_lots(
        win_rate=0.52,         # From backtest
        reward_risk=1.5,       # Avg win / avg loss
        current_atr=45.0,      # Underlying ATR (points)
        option_premium=120.0,  # Current option LTP
        open_exposure=6000.0,  # Total premium in existing positions
    )
"""

import math
from typing import Optional

from core.logger import get_logger

logger = get_logger("position_sizer")


class PositionSizer:
    """
    Dynamic position sizer.
    """

    def __init__(self, config: dict):
        sizing_cfg = config.get("sizing", {})
        trading_cfg = config.get("trading", {})
        risk_cfg    = config.get("risk", {})

        self._total_capital: float = float(sizing_cfg.get("total_capital", 500000))
        self._lot_size: int        = int(trading_cfg.get("lot_size", 50))   # NIFTY = 50

        # Kelly limits
        self._min_fraction: float = float(sizing_cfg.get("min_fraction", 0.01))   # 1%
        self._max_fraction: float = float(sizing_cfg.get("max_fraction", 0.05))   # 5%
        self._kelly_divisor: float = float(sizing_cfg.get("kelly_divisor", 2.0))  # Half-Kelly

        # Single trade hard cap
        self._max_single_trade_pct: float = float(
            sizing_cfg.get("max_single_trade_pct", 0.04)  # 4% of capital
        )

        # Portfolio heat limit
        self._max_portfolio_heat_pct: float = float(
            sizing_cfg.get("max_portfolio_heat_pct", 0.10)  # 10% of capital max at risk
        )

        # Volatility reference
        self._reference_atr: float = float(sizing_cfg.get("reference_atr", 50.0))

        # Maximum lots per trade
        self._max_lots: int = int(sizing_cfg.get("max_lots", 10))
        self._min_lots: int = int(sizing_cfg.get("min_lots", 1))

    def compute_lots(
        self,
        win_rate: float,
        reward_risk: float,
        current_atr: float,
        option_premium: float,
        open_exposure: float = 0.0,
        override_fraction: Optional[float] = None,
    ) -> int:
        """
        Returns number of lots to trade.
        Returns 0 if inputs are invalid or capital is insufficient.
        """
        # --- Input validation ---
        if option_premium <= 0:
            logger.warning("PositionSizer: invalid option_premium <= 0")
            return 0
        if current_atr <= 0:
            logger.warning("PositionSizer: invalid current_atr <= 0")
            return 0
        if not (0 < win_rate < 1):
            logger.warning(f"PositionSizer: invalid win_rate={win_rate}")
            return 0
        if reward_risk <= 0:
            logger.warning(f"PositionSizer: invalid reward_risk={reward_risk}")
            return 0

        # --- Available capital after existing exposure ---
        available_capital = self._total_capital - open_exposure
        portfolio_heat_pct = open_exposure / self._total_capital if self._total_capital > 0 else 0.0

        if portfolio_heat_pct >= self._max_portfolio_heat_pct:
            logger.warning(
                f"PositionSizer: portfolio heat {portfolio_heat_pct*100:.1f}% "
                f">= max {self._max_portfolio_heat_pct*100:.1f}%. Returning 0 lots."
            )
            return 0

        if override_fraction is not None:
            fraction = max(self._min_fraction, min(override_fraction, self._max_fraction))
        else:
            fraction = self._kelly_fraction(win_rate, reward_risk, current_atr)

        # Scale by remaining heat budget
        heat_remaining_pct = self._max_portfolio_heat_pct - portfolio_heat_pct
        fraction = min(fraction, heat_remaining_pct)

        # Hard single-trade cap
        fraction = min(fraction, self._max_single_trade_pct)

        capital_to_risk = self._total_capital * fraction
        cost_per_lot = option_premium * self._lot_size
        if cost_per_lot <= 0:
            return 0

        lots = int(math.floor(capital_to_risk / cost_per_lot))
        lots = max(self._min_lots, min(lots, self._max_lots))

        # Final capital check
        if lots * cost_per_lot > available_capital:
            lots_affordable = int(math.floor(available_capital / cost_per_lot))
            lots = max(0, min(lots, lots_affordable))

        logger.info(
            f"PositionSizer: win_rate={win_rate:.2f} rr={reward_risk:.2f} "
            f"atr={current_atr:.1f} premium={option_premium:.1f} "
            f"fraction={fraction*100:.2f}% → {lots} lots "
            f"(risk=₹{lots*cost_per_lot:,.0f})"
        )
        return lots

    def _kelly_fraction(
        self,
        win_rate: float,
        reward_risk: float,
        current_atr: float,
    ) -> float:
        """
        Fractional Kelly with volatility adjustment.
        """
        raw_kelly = win_rate - (1 - win_rate) / reward_risk
        if raw_kelly <= 0:
            return self._min_fraction  # Negative edge: use minimum

        # Half-Kelly (safer in practice)
        half_kelly = raw_kelly / self._kelly_divisor

        # Volatility scalar: reduce size when vol is high vs reference
        vol_scalar = min(1.0, self._reference_atr / max(current_atr, 1.0))
        adjusted = half_kelly * vol_scalar

        return max(self._min_fraction, min(adjusted, self._max_fraction))

    @property
    def total_capital(self) -> float:
        return self._total_capital

    def update_capital(self, new_capital: float):
        """Update total capital (e.g. after adding funds or after losses)."""
        if new_capital > 0:
            self._total_capital = new_capital
            logger.info(f"PositionSizer: total capital updated to ₹{new_capital:,.0f}")
