"""
WebSocket Handler (v2)
- Wraps broker WS subscription
- Auto-reconnect with exponential backoff (1s → 120s)
- Tick validation gate (configurable injected validator)
- Routes valid ticks to OHLC aggregator
"""

import asyncio
import time
from typing import Callable, List, Optional

from core.broker_base import BrokerBase
from core.logger import get_logger
from core.ohlc_aggregator import OHLCAggregator, Tick

logger = get_logger("websocket_handler")


class WebSocketHandler:

    MIN_RECONNECT_DELAY = 1.0
    MAX_RECONNECT_DELAY = 120.0
    RECONNECT_BACKOFF   = 2.0

    def __init__(self, broker: BrokerBase, aggregator: OHLCAggregator, symbols: List[str]):
        self._broker     = broker
        self._aggregator = aggregator
        self._symbols    = symbols
        self._running    = False
        self._reconnect_delay = self.MIN_RECONNECT_DELAY
        self._connect_time: Optional[float] = None
        self._tick_count: int = 0
        self._last_tick_time: Optional[float] = None
        self._tick_validator: Optional[Callable] = None  # NEW v2
        self._external_tick_handler: Optional[Callable] = None

    def set_tick_validator(self, validator: Callable):
        """Inject a tick validator. Called before aggregator ingestion."""
        self._tick_validator = validator

    def add_tick_handler(self, handler: Callable):
        self._external_tick_handler = handler

    async def run(self, stop_event: asyncio.Event):
        self._running = True
        logger.info(f"WebSocketHandler starting. Symbols: {self._symbols}")

        while not stop_event.is_set():
            try:
                await self._connect_and_stream(stop_event)
            except asyncio.CancelledError:
                logger.info("WebSocketHandler cancelled.")
                break
            except Exception as e:
                logger.error(f"WebSocket connection error: {e}")

            if stop_event.is_set():
                break

            logger.warning(f"WebSocket disconnected. Reconnecting in {self._reconnect_delay:.1f}s...")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._reconnect_delay)
                break
            except asyncio.TimeoutError:
                pass

            self._reconnect_delay = min(
                self._reconnect_delay * self.RECONNECT_BACKOFF,
                self.MAX_RECONNECT_DELAY,
            )

        self._running = False
        logger.info("WebSocketHandler stopped.")

    async def _connect_and_stream(self, stop_event: asyncio.Event):
        connected_event   = asyncio.Event()
        disconnected_event = asyncio.Event()

        async def on_tick(tick: Tick):
            self._tick_count += 1
            self._last_tick_time = time.monotonic()

            # v2: validate before forwarding
            if self._tick_validator and not self._tick_validator(tick):
                return

            await self._aggregator.ingest_tick(tick)
            if self._external_tick_handler:
                await self._external_tick_handler(tick)

        async def on_connect():
            self._connect_time = time.monotonic()
            self._reconnect_delay = self.MIN_RECONNECT_DELAY
            logger.info(f"WebSocket connected. Subscribed to {len(self._symbols)} symbols.")
            connected_event.set()

        async def on_disconnect(code, reason):
            logger.warning(f"WebSocket disconnected: code={code}, reason={reason}")
            disconnected_event.set()

        async def on_error(code, reason):
            logger.error(f"WebSocket error: code={code}, reason={reason}")
            disconnected_event.set()

        ws_task = asyncio.create_task(
            self._broker.subscribe_ticks(
                symbols=self._symbols,
                on_tick=on_tick,
                on_connect=on_connect,
                on_disconnect=on_disconnect,
                on_error=on_error,
            )
        )
        health_task = asyncio.create_task(
            self._health_check(disconnected_event, stop_event)
        )

        try:
            await asyncio.wait(
                [ws_task,
                 asyncio.create_task(disconnected_event.wait()),
                 asyncio.create_task(stop_event.wait())],
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            ws_task.cancel()
            health_task.cancel()
            with asyncio.suppress(asyncio.CancelledError):
                await ws_task
                await health_task

    async def _health_check(self, disconnected_event: asyncio.Event, stop_event: asyncio.Event):
        NO_TICK_TIMEOUT = 300
        CHECK_INTERVAL  = 30
        await asyncio.sleep(60)
        while not disconnected_event.is_set() and not stop_event.is_set():
            await asyncio.sleep(CHECK_INTERVAL)
            if self._last_tick_time and (time.monotonic() - self._last_tick_time) > NO_TICK_TIMEOUT:
                logger.warning(f"No ticks for {NO_TICK_TIMEOUT}s. Triggering reconnect.")
                disconnected_event.set()
                break
            if self._last_tick_time:
                elapsed = time.monotonic() - self._last_tick_time
                logger.debug(f"Health: {self._tick_count} total ticks, last {elapsed:.0f}s ago")

    @property
    def is_connected(self) -> bool:
        return self._running and (
            self._connect_time is not None and
            (self._last_tick_time is None or time.monotonic() - self._last_tick_time < 300)
        )

    @property
    def tick_count(self) -> int:
        return self._tick_count
