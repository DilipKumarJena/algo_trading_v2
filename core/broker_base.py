"""
Abstract broker interface.
All broker adapters must implement this contract.
"""

import abc
from datetime import date
from typing import Any, Callable, Dict, List, Optional

import pandas as pd


class BrokerBase(abc.ABC):
    """
    Abstract base class for all broker adapters.
    Implementations: ZerodhaAdapter, AngelOneAdapter, FyersAdapter, UpstoxAdapter.
    """

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def connect(self) -> bool:
        """Authenticate and establish session. Returns True on success."""
        ...

    @abc.abstractmethod
    async def disconnect(self):
        """Clean up session, close WebSocket connections."""
        ...

    # ------------------------------------------------------------------
    # Market data (REST)
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        """
        Returns last traded price for each symbol.
        symbol format is broker-specific (adapter normalises internally).
        """
        ...

    @abc.abstractmethod
    async def fetch_historical(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "minute",  # "minute" | "day" | "5minute" | "15minute"
    ) -> pd.DataFrame:
        """
        Returns OHLCV DataFrame with columns:
        timestamp (UTC), open, high, low, close, volume
        """
        ...

    @abc.abstractmethod
    async def get_option_chain(
        self,
        underlying: str,
        expiry: date,
    ) -> pd.DataFrame:
        """
        Returns option chain with columns:
        strike, ce_ltp, pe_ltp, ce_oi, pe_oi, ce_volume, pe_volume
        """
        ...

    @abc.abstractmethod
    async def get_expiries(self, underlying: str) -> List[date]:
        """Returns list of available expiry dates for an underlying."""
        ...

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def place_order(
        self,
        symbol: str,
        transaction_type: str,      # "BUY" | "SELL"
        quantity: int,
        order_type: str = "MARKET", # "MARKET" | "LIMIT"
        price: float = 0.0,
        product: str = "MIS",       # "MIS" | "NRML" | "CNC"
        tag: str = "",              # Client-side idempotency tag
    ) -> Dict[str, Any]:
        """
        Places an order. Returns dict with at minimum:
        {"order_id": str, "status": str, "raw": <broker response>}
        """
        ...

    @abc.abstractmethod
    async def get_order_status(self, order_id: str) -> Dict[str, Any]:
        """
        Returns order status dict:
        {"order_id", "status", "filled_qty", "avg_price", "raw"}
        status values: PENDING | OPEN | COMPLETE | CANCELLED | REJECTED
        """
        ...

    @abc.abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order. Returns True on success."""
        ...

    @abc.abstractmethod
    async def get_positions(self) -> List[Dict[str, Any]]:
        """Returns list of current open positions."""
        ...

    # ------------------------------------------------------------------
    # WebSocket streaming
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def subscribe_ticks(
        self,
        symbols: List[str],
        on_tick: Callable,           # async def on_tick(tick: Tick) -> None
        on_connect: Optional[Callable] = None,
        on_disconnect: Optional[Callable] = None,
        on_error: Optional[Callable] = None,
    ):
        """
        Subscribe to real-time tick feed.
        Runs the WebSocket loop indefinitely (call in a separate task).
        """
        ...

    # ------------------------------------------------------------------
    # Symbol helpers (broker-specific format)
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def format_option_symbol(
        self,
        underlying: str,    # e.g. "NIFTY"
        expiry: date,
        strike: int,
        option_type: str,   # "CE" | "PE"
    ) -> str:
        """Returns the broker-specific symbol string for an options contract."""
        ...

    @abc.abstractmethod
    def get_instrument_token(self, symbol: str) -> Optional[int]:
        """Returns internal instrument token (needed by some brokers for WS)."""
        ...


# ---------------------------------------------------------------------------
# Broker registry
# ---------------------------------------------------------------------------

_BROKER_REGISTRY: Dict[str, type] = {}


def register_broker(name: str):
    """Decorator to register a broker adapter class."""
    def decorator(cls):
        _BROKER_REGISTRY[name] = cls
        return cls
    return decorator


def get_broker(name: str, config: Dict[str, Any]) -> BrokerBase:
    """Factory: instantiate broker adapter by name."""
    # Lazy imports to avoid circular deps
    if name not in _BROKER_REGISTRY:
        _import_broker(name)
    cls = _BROKER_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown broker: {name}. Available: {list(_BROKER_REGISTRY)}")
    return cls(config)


def _import_broker(name: str):
    """Trigger import so @register_broker decorator fires."""
    if name == "zerodha":
        import brokers.zerodha  # noqa
    elif name == "angelone":
        import brokers.angelone  # noqa
    elif name == "fyers":
        import brokers.fyers  # noqa
    elif name == "upstox":
        import brokers.upstox  # noqa
    else:
        raise ValueError(f"No broker module for: {name}")
