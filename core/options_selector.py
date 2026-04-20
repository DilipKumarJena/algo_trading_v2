"""
Options Selector
- Selects nearest expiry
- Selects ATM strike ± configured range
- Generates correct broker symbol format
"""

import asyncio
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.broker_base import BrokerBase
from core.logger import get_logger

logger = get_logger("options_selector")


# Strike step sizes for major underlyings
STRIKE_STEPS = {
    "NIFTY": 50,
    "BANKNIFTY": 100,
    "FINNIFTY": 50,
    "MIDCPNIFTY": 25,
    "SENSEX": 100,
}


class OptionsSelector:
    """
    Selects the correct options contract for trading based on:
    - Current LTP of underlying
    - Configured ATM offset range
    - Nearest weekly/monthly expiry
    - Option type (CE for bullish, PE for bearish)
    """

    def __init__(self, broker: BrokerBase, config: dict):
        self._broker = broker
        self._cfg = config
        # Cache expiries to avoid repeated API calls
        self._expiry_cache: Dict[str, List[date]] = {}
        self._expiry_cache_time: Optional[datetime] = None

    async def get_atm_strike(self, underlying: str, ltp: float) -> int:
        """Round LTP to nearest valid strike for the underlying."""
        step = STRIKE_STEPS.get(underlying, 50)
        atm = round(ltp / step) * step
        return int(atm)

    async def get_nearest_expiry(self, underlying: str, expiry_preference: str = "weekly") -> Optional[date]:
        """
        Returns the nearest expiry date.
        expiry_preference: "weekly" (default) or "monthly"
        """
        # Refresh cache every 30 minutes
        now = datetime.utcnow()
        if (
            underlying not in self._expiry_cache
            or self._expiry_cache_time is None
            or (now - self._expiry_cache_time).total_seconds() > 1800
        ):
            try:
                expiries = await self._broker.get_expiries(underlying)
                self._expiry_cache[underlying] = sorted(expiries)
                self._expiry_cache_time = now
                logger.debug(f"Fetched {len(expiries)} expiries for {underlying}")
            except Exception as e:
                logger.error(f"Failed to fetch expiries for {underlying}: {e}")
                return self._synthetic_expiry()

        expiries = self._expiry_cache.get(underlying, [])
        if not expiries:
            return self._synthetic_expiry()

        today = date.today()
        future = [e for e in expiries if e >= today]
        if not future:
            return self._synthetic_expiry()

        if expiry_preference == "monthly":
            # Find last Thursday of current/next month
            monthly = [e for e in future if self._is_monthly_expiry(e)]
            if monthly:
                return monthly[0]

        return future[0]  # nearest (weekly) expiry

    def _is_monthly_expiry(self, expiry: date) -> bool:
        """Monthly expiry is the last Thursday of the month."""
        if expiry.weekday() != 3:  # Not Thursday
            return False
        next_week = expiry + timedelta(days=7)
        return next_week.month != expiry.month

    def _synthetic_expiry(self) -> date:
        """
        Fallback: calculate next Thursday from today.
        Used when broker API doesn't return expiries.
        """
        today = date.today()
        days_until_thursday = (3 - today.weekday()) % 7
        if days_until_thursday == 0:
            days_until_thursday = 7  # Use next Thursday if today is Thursday
        return today + timedelta(days=days_until_thursday)

    async def select_contract(
        self,
        underlying: str,
        ltp: float,
        option_type: str,         # "CE" or "PE"
        atm_offset: int = 0,      # +1 = one strike OTM, -1 = one strike ITM
        expiry_preference: str = "weekly",
    ) -> Tuple[Optional[date], int, str]:
        """
        Main selection method.
        Returns: (expiry, strike, broker_symbol)
        """
        expiry = await self.get_nearest_expiry(underlying, expiry_preference)
        atm = await self.get_atm_strike(underlying, ltp)
        step = STRIKE_STEPS.get(underlying, 50)

        # Apply offset
        if option_type == "CE":
            strike = atm + (atm_offset * step)
        else:
            strike = atm - (atm_offset * step)

        symbol = self._broker.format_option_symbol(underlying, expiry, strike, option_type)
        logger.info(
            f"Selected contract: {underlying} LTP={ltp:.1f} ATM={atm} "
            f"Strike={strike} {option_type} Expiry={expiry} → {symbol}"
        )
        return expiry, strike, symbol

    async def validate_contract(self, symbol: str, min_ltp: float = 5.0) -> bool:
        """
        Validate that a selected contract is tradeable:
        - LTP above minimum (avoid illiquid deep OTM)
        """
        try:
            ltps = await self._broker.get_ltp([symbol])
            ltp = ltps.get(symbol, 0.0)
            if ltp < min_ltp:
                logger.warning(f"Contract {symbol} LTP={ltp} below minimum {min_ltp}. Skipping.")
                return False
            return True
        except Exception as e:
            logger.error(f"validate_contract failed for {symbol}: {e}")
            return False
