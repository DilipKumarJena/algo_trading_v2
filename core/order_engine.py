"""
Order Execution Engine (v2)
============================
New in v2:
- Accepts RiskEngine, PositionSizer, PerformanceAnalytics dependencies
- Per-trade stop-loss monitoring loop
- Emergency exit callback for reconciler
- Position registry sync with reconciler
- Dynamic lot sizing via PositionSizer
"""

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set

from core.broker_base import BrokerBase
from core.logger import get_logger, log_trade
from core.options_selector import OptionsSelector
from core.risk_engine import RiskEngine
from core.position_sizer import PositionSizer
from core.performance import PerformanceAnalytics
from strategies.breakout_strategy import Signal, StrategySignal

logger = get_logger("order_engine")

ORDER_LOG_PATH = Path("logs/orders.jsonl")


class OrderState(str, Enum):
    PENDING   = "PENDING"
    SUBMITTED = "SUBMITTED"
    OPEN      = "OPEN"
    COMPLETE  = "COMPLETE"
    CANCELLED = "CANCELLED"
    REJECTED  = "REJECTED"
    FAILED    = "FAILED"


@dataclass
class ManagedOrder:
    order_id: str
    client_tag: str
    symbol: str
    underlying: str
    option_type: str
    transaction_type: str
    quantity: int
    order_type: str
    state: OrderState
    submitted_at: datetime
    filled_qty: int = 0
    avg_price: float = 0.0
    attempts: int = 0
    last_error: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["state"] = self.state.value
        d["submitted_at"] = self.submitted_at.isoformat()
        return d


@dataclass
class OpenPosition:
    """Tracks a live position for stop-loss monitoring."""
    symbol: str
    option_type: str
    quantity: int
    entry_premium: float
    entry_time: datetime
    order_id: str
    current_premium: float = 0.0


class OrderExecutionEngine:

    MAX_RETRIES          = 3
    RETRY_DELAY          = 2.0
    STATUS_POLL_INTERVAL = 3.0
    STATUS_POLL_TIMEOUT  = 60.0
    SL_MONITOR_INTERVAL  = 5.0   # seconds between stop-loss checks

    def __init__(
        self,
        broker: BrokerBase,
        options_selector: OptionsSelector,
        config: dict,
        risk_engine: Optional[RiskEngine] = None,
        position_sizer: Optional[PositionSizer] = None,
        performance: Optional[PerformanceAnalytics] = None,
    ):
        self._broker   = broker
        self._options  = options_selector
        self._cfg      = config
        self._risk     = risk_engine
        self._sizer    = position_sizer
        self._perf     = performance

        trading_cfg          = config.get("trading", {})
        self._underlying     = trading_cfg.get("underlying", "NIFTY")
        self._default_qty    = trading_cfg.get("quantity", 50)
        self._product        = trading_cfg.get("product", "MIS")
        self._atm_offset     = trading_cfg.get("atm_offset", 0)
        self._expiry_pref    = trading_cfg.get("expiry_preference", "weekly")
        self._dry_run        = trading_cfg.get("dry_run", False)

        # Default sizing params (used when no sizer available)
        self._default_win_rate  = float(config.get("sizing", {}).get("default_win_rate", 0.50))
        self._default_rr        = float(config.get("sizing", {}).get("default_reward_risk", 1.5))

        self._open_orders: Dict[str, ManagedOrder] = {}
        self._open_positions: Dict[str, OpenPosition] = {}
        self._fired_tags: Set[str] = set()
        self._polling_tasks: Set[asyncio.Task] = set()
        self._sl_task: Optional[asyncio.Task] = None

        ORDER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Signal handler
    # ------------------------------------------------------------------

    async def on_signal(self, signal: StrategySignal):
        if self._risk and self._risk.is_halted:
            logger.warning("Order blocked: kill switch active.")
            return

        if signal.signal == Signal.HOLD:
            return

        if signal.signal == Signal.EXIT_ALL:
            await self._exit_all_positions(signal)
            return

        option_type = "CE" if signal.signal == Signal.BUY_CE else "PE"
        tag = self._compute_tag(signal, option_type)
        if tag in self._fired_tags:
            logger.warning(f"Duplicate signal (tag={tag}). Ignoring.")
            return

        # Risk engine pre-flight
        if self._risk:
            est_premium = 100.0  # conservative estimate; will refine after contract selection
            open_count = len(self._open_positions)
            ok, reason = self._risk.pre_trade_check(
                current_open_positions=open_count,
                estimated_premium=est_premium,
                quantity=self._default_qty,
            )
            if not ok:
                logger.warning(f"Order BLOCKED by risk engine: {reason}")
                return

        # Select contract
        expiry, strike, symbol = await self._options.select_contract(
            underlying=self._underlying,
            ltp=signal.ltp,
            option_type=option_type,
            atm_offset=self._atm_offset,
            expiry_preference=self._expiry_pref,
        )

        min_ltp = self._cfg.get("risk", {}).get("min_option_ltp", 5.0)
        if not await self._options.validate_contract(symbol, min_ltp=min_ltp):
            logger.warning(f"Contract {symbol} failed liquidity check. Skipping.")
            return

        # Get actual premium for sizing
        ltps = await self._broker.get_ltp([symbol])
        actual_premium = ltps.get(symbol, 100.0)

        # Dynamic lot sizing
        quantity = self._compute_quantity(signal, actual_premium)

        self._fired_tags.add(tag)
        if self._risk:
            self._risk.record_fill(actual_premium, quantity)

        await self._place_order_with_retry(
            symbol=symbol,
            underlying=self._underlying,
            option_type=option_type,
            transaction_type="BUY",
            quantity=quantity,
            tag=tag,
            signal=signal,
            entry_premium=actual_premium,
        )

    def _compute_quantity(self, signal: StrategySignal, premium: float) -> int:
        if self._sizer is None:
            return self._default_qty

        open_exposure = sum(
            p.entry_premium * p.quantity for p in self._open_positions.values()
        )
        # Get ATR from signal metadata if available
        atr = signal.metadata.get("atr", 50.0) if signal.metadata else 50.0
        lot_size = self._cfg.get("trading", {}).get("lot_size", 50)

        lots = self._sizer.compute_lots(
            win_rate=self._default_win_rate,
            reward_risk=self._default_rr,
            current_atr=atr,
            option_premium=premium,
            open_exposure=open_exposure,
        )
        if lots == 0:
            return self._default_qty
        return lots * lot_size

    # ------------------------------------------------------------------
    # Order placement
    # ------------------------------------------------------------------

    async def _place_order_with_retry(
        self, symbol, underlying, option_type, transaction_type,
        quantity, tag, signal, entry_premium=0.0,
    ):
        managed = ManagedOrder(
            order_id="", client_tag=tag, symbol=symbol,
            underlying=underlying, option_type=option_type,
            transaction_type=transaction_type, quantity=quantity,
            order_type="MARKET", state=OrderState.PENDING,
            submitted_at=datetime.now(tz=timezone.utc),
            metadata={"signal": signal.signal.value, "reason": signal.reason},
        )

        for attempt in range(1, self.MAX_RETRIES + 1):
            managed.attempts = attempt
            try:
                if self._dry_run:
                    fake_id = f"DRY_{tag[:8]}_{int(time.time())}"
                    logger.info(f"[DRY RUN] {transaction_type} {symbol} qty={quantity} premium≈{entry_premium:.1f}")
                    managed.order_id = fake_id
                    managed.state = OrderState.COMPLETE
                    managed.filled_qty = quantity
                    managed.avg_price = entry_premium
                    self._register_position(managed, entry_premium)
                    self._persist_order(managed)
                    return

                result = await self._broker.place_order(
                    symbol=symbol, transaction_type=transaction_type,
                    quantity=quantity, order_type="MARKET",
                    product=self._product, tag=tag[:20],
                )
                managed.order_id = result["order_id"]
                managed.state = OrderState.SUBMITTED
                self._open_orders[managed.order_id] = managed
                self._persist_order(managed)
                log_trade("ORDER_SUBMITTED", order_id=managed.order_id,
                          symbol=symbol, qty=quantity, side=transaction_type,
                          tag=tag, attempt=attempt)

                task = asyncio.create_task(
                    self._poll_order_status(managed, entry_premium)
                )
                self._polling_tasks.add(task)
                task.add_done_callback(self._polling_tasks.discard)
                return

            except Exception as e:
                managed.last_error = str(e)
                logger.error(f"Order placement failed (attempt {attempt}/{self.MAX_RETRIES}): {e}")
                if attempt < self.MAX_RETRIES:
                    await asyncio.sleep(self.RETRY_DELAY * attempt)

        managed.state = OrderState.FAILED
        self._persist_order(managed)
        log_trade("ORDER_FAILED", symbol=symbol, tag=tag, error=managed.last_error)
        logger.error(f"Order permanently failed after {self.MAX_RETRIES} attempts: {symbol}")

    def _register_position(self, order: ManagedOrder, entry_premium: float):
        """Register a filled order as an open position."""
        pos = OpenPosition(
            symbol=order.symbol,
            option_type=order.option_type,
            quantity=order.filled_qty or order.quantity,
            entry_premium=entry_premium,
            entry_time=datetime.now(tz=timezone.utc),
            order_id=order.order_id,
            current_premium=entry_premium,
        )
        self._open_positions[order.symbol] = pos
        if not self._sl_task or self._sl_task.done():
            self._sl_task = asyncio.create_task(self._stop_loss_monitor())

    # ------------------------------------------------------------------
    # Status polling
    # ------------------------------------------------------------------

    async def _poll_order_status(self, order: ManagedOrder, entry_premium: float):
        start = time.monotonic()
        terminal = {OrderState.COMPLETE, OrderState.CANCELLED, OrderState.REJECTED, OrderState.FAILED}

        while time.monotonic() - start < self.STATUS_POLL_TIMEOUT:
            await asyncio.sleep(self.STATUS_POLL_INTERVAL)
            try:
                status = await self._broker.get_order_status(order.order_id)
                order.filled_qty = status.get("filled_qty", order.filled_qty)
                order.avg_price = status.get("avg_price", order.avg_price)
                new_state = self._map_status(status.get("status", "UNKNOWN").upper())

                if new_state != order.state:
                    order.state = new_state
                    self._persist_order(order)
                    log_trade("ORDER_STATUS_UPDATE", order_id=order.order_id,
                              status=new_state.value, filled_qty=order.filled_qty,
                              avg_price=order.avg_price)

                if new_state in terminal:
                    if new_state == OrderState.COMPLETE:
                        self._open_orders.pop(order.order_id, None)
                        actual_premium = order.avg_price or entry_premium
                        self._register_position(order, actual_premium)
                        if self._risk:
                            self._risk.record_fill(actual_premium, order.filled_qty)
                    return
            except Exception as e:
                logger.warning(f"Status poll error for {order.order_id}: {e}")

        logger.warning(f"Order {order.order_id} polling timed out")

    def _map_status(self, broker_status: str) -> OrderState:
        return {
            "COMPLETE": OrderState.COMPLETE, "FILLED": OrderState.COMPLETE,
            "CANCELLED": OrderState.CANCELLED, "REJECTED": OrderState.REJECTED,
            "OPEN": OrderState.OPEN, "PENDING": OrderState.PENDING,
            "TRIGGER PENDING": OrderState.PENDING,
        }.get(broker_status, OrderState.OPEN)

    # ------------------------------------------------------------------
    # Stop-loss monitor
    # ------------------------------------------------------------------

    async def _stop_loss_monitor(self):
        """Background task: check option LTP against stop-loss threshold."""
        logger.info("Stop-loss monitor started.")
        while self._open_positions:
            await asyncio.sleep(self.SL_MONITOR_INTERVAL)
            for symbol, pos in list(self._open_positions.items()):
                try:
                    ltps = await self._broker.get_ltp([symbol])
                    current = ltps.get(symbol, pos.current_premium)
                    pos.current_premium = current

                    if self._risk and self._risk.should_stop_loss(pos.entry_premium, current):
                        logger.warning(
                            f"STOP-LOSS HIT: {symbol} "
                            f"entry={pos.entry_premium:.1f} current={current:.1f}. "
                            f"Exiting position."
                        )
                        await self._exit_position(pos, reason="stop_loss")
                except Exception as e:
                    logger.warning(f"SL monitor error for {symbol}: {e}")
        logger.info("Stop-loss monitor exited (no open positions).")

    async def _exit_position(self, pos: OpenPosition, reason: str = "signal"):
        """Exit a single position."""
        from strategies.breakout_strategy import Signal, StrategySignal
        from datetime import timezone
        from datetime import datetime as dt
        tag = hashlib.sha256(f"EXIT:{pos.symbol}:{reason}:{dt.now().date()}".encode()).hexdigest()[:24]
        managed = ManagedOrder(
            order_id="", client_tag=tag, symbol=pos.symbol,
            underlying=self._underlying, option_type="EXIT",
            transaction_type="SELL", quantity=pos.quantity,
            order_type="MARKET", state=OrderState.PENDING,
            submitted_at=dt.now(tz=timezone.utc),
            metadata={"reason": reason},
        )
        # simplified: just attempt one sell
        try:
            if not self._dry_run:
                result = await self._broker.place_order(
                    symbol=pos.symbol, transaction_type="SELL",
                    quantity=pos.quantity, order_type="MARKET",
                    product=self._product, tag=tag[:20],
                )
                managed.order_id = result["order_id"]
                managed.state = OrderState.SUBMITTED
            else:
                managed.order_id = f"DRY_EXIT_{tag[:8]}"
                managed.state = OrderState.COMPLETE

            log_trade("EXIT_ORDER", symbol=pos.symbol, reason=reason,
                      entry=pos.entry_premium, current=pos.current_premium,
                      qty=pos.quantity)

            # Record performance
            if self._perf:
                self._perf.record_trade(
                    symbol=pos.symbol,
                    entry_price=pos.entry_premium,
                    exit_price=pos.current_premium,
                    quantity=pos.quantity,
                    entry_time=pos.entry_time,
                    exit_time=dt.now(tz=timezone.utc),
                    direction=pos.option_type,
                )
            # Record P&L in risk engine
            if self._risk:
                self._risk.record_close(
                    entry_premium=pos.entry_premium,
                    exit_premium=pos.current_premium,
                    quantity=pos.quantity,
                )

            self._open_positions.pop(pos.symbol, None)

        except Exception as e:
            logger.error(f"Exit order failed for {pos.symbol}: {e}")

    # ------------------------------------------------------------------
    # Exit all
    # ------------------------------------------------------------------

    async def _exit_all_positions(self, signal: StrategySignal):
        logger.info("EXIT_ALL signal received. Closing all positions.")
        for pos in list(self._open_positions.values()):
            await self._exit_position(pos, reason="exit_signal")

        # Also check broker positions for any orphans
        try:
            positions = await self._broker.get_positions()
            for pos in positions:
                qty = pos.get("quantity") or pos.get("qty", 0)
                sym = pos.get("tradingsymbol") or pos.get("symbol", "")
                if qty == 0 or not sym:
                    continue
                if sym not in self._open_positions:
                    sell_side = "SELL" if qty > 0 else "BUY"
                    try:
                        await self._broker.place_order(
                            symbol=sym, transaction_type=sell_side,
                            quantity=abs(qty), order_type="MARKET",
                            product=self._product, tag="EXITALL",
                        )
                        logger.info(f"Closed orphan position: {sym} qty={qty}")
                    except Exception as e:
                        logger.error(f"Failed to exit orphan {sym}: {e}")
        except Exception as e:
            logger.error(f"get_positions failed during EXIT_ALL: {e}")

    async def emergency_exit(self, symbol: str, qty: int):
        """Called by reconciler for phantom positions."""
        logger.critical(f"EMERGENCY EXIT: {symbol} qty={qty}")
        try:
            await self._broker.place_order(
                symbol=symbol, transaction_type="SELL",
                quantity=abs(qty), order_type="MARKET",
                product=self._product, tag="EMERGENCY",
            )
            log_trade("EMERGENCY_EXIT", symbol=symbol, qty=qty)
        except Exception as e:
            logger.error(f"Emergency exit FAILED for {symbol}: {e}")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist_order(self, order: ManagedOrder):
        try:
            with open(ORDER_LOG_PATH, "a") as f:
                f.write(json.dumps(order.to_dict()) + "\n")
        except Exception as e:
            logger.error(f"Order persistence failed: {e}")

    @staticmethod
    def _compute_tag(signal: StrategySignal, option_type: str) -> str:
        raw = f"{signal.underlying}:{signal.signal.value}:{option_type}:{signal.timestamp.date()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def get_open_orders(self) -> List[ManagedOrder]:
        return list(self._open_orders.values())

    def get_open_positions(self) -> Dict[str, OpenPosition]:
        return dict(self._open_positions)

    async def cancel_all_pending(self):
        for order in list(self._open_orders.values()):
            if order.state in {OrderState.PENDING, OrderState.SUBMITTED, OrderState.OPEN}:
                success = await self._broker.cancel_order(order.order_id)
                if success:
                    order.state = OrderState.CANCELLED
                    self._persist_order(order)
                    logger.info(f"Cancelled order {order.order_id}")
