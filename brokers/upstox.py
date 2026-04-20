"""
Upstox broker adapter.
Requires: upstox-python-sdk>=2.0.0
"""

import asyncio
import threading
import time
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from core.broker_base import BrokerBase, register_broker
from core.logger import get_logger
from core.ohlc_aggregator import Tick

logger = get_logger("broker.upstox")

try:
    import upstox_client
    from upstox_client.feeder.uplink_client_2 import UplinkClient2 as UpstoxWS
except ImportError:
    upstox_client = None
    UpstoxWS = None
    logger.warning("upstox-python-sdk not installed. Install: pip install upstox-python-sdk")


@register_broker("upstox")
class UpstoxAdapter(BrokerBase):
    """
    Upstox API v2 adapter.

    Config keys:
        api_key, api_secret, access_token
    """

    INTERVAL_MAP = {
        "minute": "1minute",
        "30minute": "30minute",
        "day": "day",
        "week": "week",
        "month": "month",
    }

    def __init__(self, config: Dict[str, Any]):
        self._cfg = config
        self._configuration: Optional[Any] = None
        self._api_client: Optional[Any] = None
        self._market_api: Optional[Any] = None
        self._order_api: Optional[Any] = None
        self._portfolio_api: Optional[Any] = None
        self._ws_client: Optional[Any] = None

    async def connect(self) -> bool:
        if upstox_client is None:
            raise RuntimeError("upstox-python-sdk not installed.")
        try:
            self._configuration = upstox_client.Configuration()
            self._configuration.access_token = self._cfg["access_token"]

            self._api_client = upstox_client.ApiClient(self._configuration)
            self._market_api = upstox_client.MarketQuoteApi(self._api_client)
            self._order_api = upstox_client.OrderApi(self._api_client)
            self._portfolio_api = upstox_client.PortfolioApi(self._api_client)

            loop = asyncio.get_event_loop()
            profile_api = upstox_client.UserApi(self._api_client)
            resp = await loop.run_in_executor(None, lambda: profile_api.get_profile(api_version="2.0"))
            logger.info(f"Upstox connected: {resp.data.user_name if resp.data else 'unknown'}")
            return True
        except Exception as e:
            logger.error(f"Upstox connect failed: {e}")
            return False

    async def disconnect(self):
        logger.info("Upstox disconnected.")

    async def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        loop = asyncio.get_event_loop()
        try:
            sym_str = ",".join(symbols)
            resp = await loop.run_in_executor(
                None,
                lambda: self._market_api.get_full_market_quote(sym_str, api_version="2.0")
            )
            results = {}
            if resp.data:
                for sym, data in resp.data.items():
                    results[sym] = float(data.last_price)
            return results
        except Exception as e:
            logger.error(f"Upstox get_ltp failed: {e}")
            return {}

    async def fetch_historical(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "minute",
    ) -> pd.DataFrame:
        loop = asyncio.get_event_loop()
        upstox_interval = self.INTERVAL_MAP.get(interval, "1minute")
        hist_api = upstox_client.HistoryApi(self._api_client)

        try:
            resp = await loop.run_in_executor(
                None,
                lambda: hist_api.get_historical_candle_data1(
                    instrument_key=symbol,
                    interval=upstox_interval,
                    to_date=end.strftime("%Y-%m-%d"),
                    from_date=start.strftime("%Y-%m-%d"),
                    api_version="2.0",
                )
            )
            if not resp.data or not resp.data.candles:
                return pd.DataFrame()

            rows = []
            for c in resp.data.candles:
                # Upstox: [timestamp, open, high, low, close, volume, oi]
                rows.append({
                    "timestamp": pd.to_datetime(c[0], utc=True),
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": int(c[5]),
                    "oi": int(c[6]) if len(c) > 6 else 0,
                    "symbol": symbol,
                })
            return pd.DataFrame(rows)
        except Exception as e:
            logger.error(f"Upstox fetch_historical failed for {symbol}: {e}")
            return pd.DataFrame()

    async def get_option_chain(self, underlying: str, expiry: date) -> pd.DataFrame:
        loop = asyncio.get_event_loop()
        try:
            options_api = upstox_client.OptionsApi(self._api_client)
            resp = await loop.run_in_executor(
                None,
                lambda: options_api.get_option_contracts(
                    instrument_key=f"NSE_INDEX|{underlying}",
                    expiry_date=expiry.strftime("%Y-%m-%d"),
                    api_version="2.0",
                )
            )
            if not resp.data:
                return pd.DataFrame()
            rows = []
            for item in resp.data:
                rows.append({
                    "strike": item.strike_price,
                    "option_type": item.option_type,
                    "tradingsymbol": item.trading_symbol,
                    "instrument_key": item.instrument_key,
                    "expiry": expiry,
                })
            return pd.DataFrame(rows)
        except Exception as e:
            logger.error(f"Upstox get_option_chain failed: {e}")
            return pd.DataFrame()

    async def get_expiries(self, underlying: str) -> List[date]:
        loop = asyncio.get_event_loop()
        try:
            options_api = upstox_client.OptionsApi(self._api_client)
            resp = await loop.run_in_executor(
                None,
                lambda: options_api.get_put_call_option_chain(
                    instrument_key=f"NSE_INDEX|{underlying}",
                    expiry_date=date.today().strftime("%Y-%m-%d"),
                    api_version="2.0",
                )
            )
            # Parse expiry list from response metadata
            return []
        except Exception as e:
            logger.error(f"Upstox get_expiries failed: {e}")
            return []

    async def place_order(
        self,
        symbol: str,
        transaction_type: str,
        quantity: int,
        order_type: str = "MARKET",
        price: float = 0.0,
        product: str = "MIS",
        tag: str = "",
    ) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        order_req = upstox_client.PlaceOrderRequest(
            instrument_token=symbol,
            transaction_type=transaction_type,
            quantity=quantity,
            order_type=order_type,
            product=product,
            validity="DAY",
            price=price if order_type == "LIMIT" else 0,
            tag=tag[:20] if tag else None,
            disclosed_quantity=0,
            trigger_price=0,
            is_amo=False,
        )
        try:
            resp = await loop.run_in_executor(
                None,
                lambda: self._order_api.place_order(order_req, api_version="2.0")
            )
            order_id = resp.data.order_id
            logger.info(f"Upstox order placed: {order_id}")
            return {"order_id": str(order_id), "status": "PENDING", "raw": resp.data}
        except Exception as e:
            logger.error(f"Upstox place_order failed: {e}")
            raise

    async def get_order_status(self, order_id: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(
                None,
                lambda: self._order_api.get_order_details(order_id=order_id, api_version="2.0")
            )
            o = resp.data
            return {
                "order_id": order_id,
                "status": o.status,
                "filled_qty": o.filled_quantity,
                "avg_price": o.average_price,
                "raw": o,
            }
        except Exception as e:
            logger.error(f"Upstox get_order_status failed: {e}")
            raise

    async def cancel_order(self, order_id: str) -> bool:
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(
                None,
                lambda: self._order_api.cancel_order(order_id=order_id, api_version="2.0")
            )
            return True
        except Exception as e:
            logger.error(f"Upstox cancel_order failed: {e}")
            return False

    async def get_positions(self) -> List[Dict[str, Any]]:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._portfolio_api.get_positions(api_version="2.0")
            )
            return [p.to_dict() for p in (resp.data or [])]
        except Exception as e:
            logger.error(f"Upstox get_positions failed: {e}")
            return []

    async def subscribe_ticks(
        self,
        symbols: List[str],
        on_tick: Callable,
        on_connect: Optional[Callable] = None,
        on_disconnect: Optional[Callable] = None,
        on_error: Optional[Callable] = None,
    ):
        """Upstox uses protobuf-based WebSocket feed."""
        if UpstoxWS is None:
            raise RuntimeError("Upstox WebSocket not available.")

        loop = asyncio.get_event_loop()

        def _on_message(message):
            try:
                # message is parsed protobuf FeedResponse
                for key, feed in message.feeds.items():
                    ltp = feed.ff.market_ff.ltpc.ltp if hasattr(feed, "ff") else 0.0
                    tick = Tick(
                        symbol=key,
                        ltp=float(ltp),
                        volume=0,
                        timestamp=time.time(),
                        oi=0,
                    )
                    asyncio.run_coroutine_threadsafe(on_tick(tick), loop)
            except Exception as e:
                logger.error(f"Upstox tick parse error: {e}")

        def _on_open():
            logger.info("Upstox WebSocket connected.")
            if on_connect:
                asyncio.run_coroutine_threadsafe(on_connect(), loop)

        def _on_close():
            logger.warning("Upstox WebSocket closed.")
            if on_disconnect:
                asyncio.run_coroutine_threadsafe(on_disconnect(1000, "closed"), loop)

        def _on_error(err):
            logger.error(f"Upstox WebSocket error: {err}")
            if on_error:
                asyncio.run_coroutine_threadsafe(on_error(err, ""), loop)

        ws = UpstoxWS(
            access_token=self._cfg["access_token"],
            on_message=_on_message,
            on_open=_on_open,
            on_close=_on_close,
            on_error=_on_error,
        )
        ws.subscribe(symbols)

        t = threading.Thread(target=ws.connect, daemon=True)
        t.start()
        while t.is_alive():
            await asyncio.sleep(1)

    def format_option_symbol(self, underlying: str, expiry: date, strike: int, option_type: str) -> str:
        """
        Upstox format: NSE_FO|<instrument_key>
        For lookup purposes returns a recognisable symbol; actual key comes from option chain.
        """
        mon = expiry.strftime("%b").upper()
        yy = expiry.strftime("%y")
        return f"NSE_FO|{underlying}{yy}{mon}{strike}{option_type}"

    def get_instrument_token(self, symbol: str) -> Optional[int]:
        # Upstox uses string instrument_key, not int token
        return None
