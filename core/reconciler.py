"""
Position Reconciler
===================
Periodically compares internal position state against the broker's
live position book and detects / corrects any mismatch.

Why this matters
----------------
Silent failures are the #1 cause of account blowups in live systems.
Scenario: your system believes it has no open position, but a partial
fill left a live position at the broker.  Without reconciliation, the
system may place a second entry, doubling exposure unknowingly.

Design
------
- Runs as a background asyncio task every `interval` seconds.
- Maintains a canonical internal view of open positions.
- On each cycle, fetches live positions from broker REST API.
- Detects four classes of mismatch:
    PHANTOM   – broker has position, system doesn't know about it
    ORPHAN    – system thinks it has position, broker doesn't
    QTY_DELTA – position exists on both sides but quantity differs
    CLEAN     – everything matches
- Action on PHANTOM: log critical + emit EXIT signal for orphan leg.
- Action on ORPHAN:  log warning + update internal state.
- Action on QTY_DELTA: log warning + attempt to adjust.

Usage
-----
    reconciler = PositionReconciler(broker, order_engine, config)
    asyncio.create_task(reconciler.run(stop_event))
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

from core.broker_base import BrokerBase
from core.logger import get_logger, log_trade

logger = get_logger("reconciler")


@dataclass
class KnownPosition:
    symbol: str
    quantity: int           # positive = long, negative = short
    entry_price: float
    entry_time: datetime
    option_type: str        # "CE" | "PE"
    order_id: str


class PositionReconciler:
    """
    Background reconciliation loop.
    Keeps internal position registry in sync with broker.
    """

    DEFAULT_INTERVAL = 30   # seconds between reconciliation cycles
    BOOT_DELAY = 15         # seconds after start before first reconcile

    def __init__(self, broker: BrokerBase, config: dict):
        self._broker = broker
        self._interval = config.get("trading", {}).get(
            "reconcile_interval", self.DEFAULT_INTERVAL
        )
        # Internal registry: symbol → KnownPosition
        self._registry: Dict[str, KnownPosition] = {}
        self._reconcile_count = 0
        self._last_reconcile: Optional[datetime] = None
        # Injected after construction to avoid circular dependency
        self._signal_callback = None  # async def callback(symbol, qty)

    def set_signal_callback(self, cb):
        """Register an async callable(symbol, qty) to trigger exit orders."""
        self._signal_callback = cb

    # ------------------------------------------------------------------
    # Internal registry management (called by order engine)
    # ------------------------------------------------------------------

    def register_position(self, pos: KnownPosition):
        self._registry[pos.symbol] = pos
        logger.debug(f"Reconciler: registered {pos.symbol} qty={pos.quantity}")

    def remove_position(self, symbol: str):
        self._registry.pop(symbol, None)
        logger.debug(f"Reconciler: removed {symbol}")

    def update_quantity(self, symbol: str, quantity: int):
        if symbol in self._registry:
            self._registry[symbol].quantity = quantity

    def get_known_positions(self) -> Dict[str, KnownPosition]:
        return dict(self._registry)

    # ------------------------------------------------------------------
    # Background loop
    # ------------------------------------------------------------------

    async def run(self, stop_event: asyncio.Event):
        logger.info(
            f"PositionReconciler starting. "
            f"Interval={self._interval}s, boot_delay={self.BOOT_DELAY}s"
        )
        # Short grace period at startup to let initial orders settle
        await asyncio.sleep(self.BOOT_DELAY)

        while not stop_event.is_set():
            try:
                await self._reconcile_once()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Reconciliation error: {e}", exc_info=True)

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._interval)
                break
            except asyncio.TimeoutError:
                pass

        logger.info("PositionReconciler stopped.")

    async def _reconcile_once(self):
        self._reconcile_count += 1
        self._last_reconcile = datetime.now(tz=timezone.utc)

        try:
            broker_positions = await self._broker.get_positions()
        except Exception as e:
            logger.error(f"Reconciler: failed to fetch broker positions: {e}")
            return

        # Build broker map: symbol → net_qty
        broker_map: Dict[str, int] = {}
        for pos in broker_positions:
            sym = pos.get("tradingsymbol") or pos.get("symbol", "")
            qty = int(pos.get("quantity") or pos.get("qty") or 0)
            if sym:
                broker_map[sym] = broker_map.get(sym, 0) + qty

        known_symbols = set(self._registry.keys())
        broker_symbols = {s for s, q in broker_map.items() if q != 0}

        phantoms = broker_symbols - known_symbols
        orphans  = known_symbols - broker_symbols
        matched  = known_symbols & broker_symbols

        # --- PHANTOM positions (broker has, we don't know about) ---
        for sym in phantoms:
            qty = broker_map[sym]
            logger.critical(
                f"🔴 PHANTOM POSITION: broker has {sym} qty={qty} "
                f"but system has no record. "
                f"Emitting emergency exit."
            )
            log_trade("RECONCILE_PHANTOM", symbol=sym, broker_qty=qty)
            await self._emit_emergency_exit(sym, qty)

        # --- ORPHAN positions (we think open, broker shows zero) ---
        for sym in orphans:
            known_qty = self._registry[sym].quantity
            logger.warning(
                f"🟡 ORPHAN POSITION: system believes {sym} qty={known_qty} "
                f"but broker shows zero. Clearing from registry."
            )
            log_trade("RECONCILE_ORPHAN", symbol=sym, internal_qty=known_qty)
            self._registry.pop(sym, None)

        # --- QUANTITY DELTA ---
        for sym in matched:
            internal_qty = self._registry[sym].quantity
            broker_qty = broker_map[sym]
            if internal_qty != broker_qty:
                logger.warning(
                    f"🟠 QTY DELTA: {sym} internal={internal_qty} broker={broker_qty}. "
                    f"Trusting broker, updating registry."
                )
                log_trade(
                    "RECONCILE_QTY_DELTA",
                    symbol=sym,
                    internal_qty=internal_qty,
                    broker_qty=broker_qty,
                )
                self._registry[sym].quantity = broker_qty
                if broker_qty == 0:
                    self._registry.pop(sym, None)

        # --- Clean state log ---
        if not phantoms and not orphans and not {s for s in matched if self._registry.get(s) and broker_map.get(s) != self._registry[s].quantity}:
            logger.debug(
                f"Reconcile #{self._reconcile_count}: CLEAN. "
                f"open_positions={len(broker_symbols)}"
            )

    async def _emit_emergency_exit(self, symbol: str, broker_qty: int):
        """Attempt to exit a phantom position via registered callback."""
        if self._signal_callback:
            try:
                await self._signal_callback(symbol, broker_qty)
            except Exception as e:
                logger.error(f"Emergency exit callback failed for {symbol}: {e}")
        else:
            logger.error(
                f"No exit callback registered. "
                f"MANUAL ACTION REQUIRED: close {symbol} qty={broker_qty}"
            )

    @property
    def summary(self) -> dict:
        return {
            "reconcile_count": self._reconcile_count,
            "last_reconcile": (
                self._last_reconcile.isoformat()
                if self._last_reconcile else None
            ),
            "known_positions": len(self._registry),
            "positions": {
                sym: {"qty": p.quantity, "entry": p.entry_price}
                for sym, p in self._registry.items()
            },
        }
