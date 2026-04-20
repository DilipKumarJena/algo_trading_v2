"""
Angel One SmartAPI broker adapter.
Requires: smartapi-python>=1.3.4, pyotp
"""

import asyncio
import json
import threading
import time
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from core.broker_base import BrokerBase, register_broker
from core.logger import get_logger
from core.ohlc_aggregator import Tick

logger = get_logger("broker.angelone")

try:
    from SmartApi import SmartConnect
    from SmartApi.smartWebSocketV2 import SmartWebSocketV2
    import pyotp
except ImportError:
    SmartConnect = None
    SmartWebSocketV2 = None
    pyotp = None
    logger.warning("SmartApi not installed. Install: pip install smartapi-python pyotp")


@register_broker("angelone")
class AngelOneAdapter(BrokerBase):
    """
    Angel One SmartAPI adapter.

    Config keys:
        api_key, client_id, password, totp_secret, feed_token (optional, auto-fetched)
    """

    INTERVAL_MAP = {
        "minute": "ONE_MINUTE",
        "3minute": "THREE_MINUTE",
        "5minute": "FIVE_MINUTE",
        "10minute": "TEN_MINUTE",
        "15minute": "FIFTEEN_MINUTE",
        "30minute": "THIRTY_MINUTE",
        "60minute": "ONE_HOUR",
        "day": "ONE_DAY",
    }

    def __init__(self, config: Dict[str, Any]):
        self._cfg = config
        self._smart: Optional[Any] = None
        self._auth_token: Optional[str] = None
        self._feed_token: Optional[str] = None
        self._ws: Optional[Any] = None
        self._scrip_map: Dict[str, str] = {}  # symbol → token
        self._token_map: Dict[str, str] = {}  # token → symbol

    async def connect(self) -> bool:
        if SmartConnect is None:
            raise RuntimeError("SmartApi not installed.")
        loop = asyncio.get_event_loop()
        try:
            totp = pyotp.TOTP(self._cfg["totp_secret"]).now()
            self._smart = SmartConnect(api_key=self._cfg["api_key"])
            data = await loop.run_in_executor(
                None,
                lambda: self._smart.generateSession(
                    self._cfg["client_id"],
                    self._cfg["password"],
                    totp
                )
            )
            if data["status"] is False:
                raise RuntimeError(f"AngelOne auth failed: {data.get('message')}")
            self._auth_token = data["data"]["jwtToken"]
            self._feed_token = data["data"]["feedToken"]
            logger.info(f"AngelOne connected: {self._cfg['client_id']}")
            return True
        except Exception as e:
            logger.error(f"AngelOne connect failed: {e}")
            return False

    async def disconnect(self):
        if self._ws:
            try:
                self._ws.close_connection()
            except Exception:
                pass
        logger.info("AngelOne disconnected.")

    async def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        loop = asyncio.get_event_loop()
        results = {}
        for sym in symbols:
            try:
                token = self.get_instrument_token(sym)
                exchange = "NFO" if "CE" in sym or "PE" in sym else "NSE"
                resp = await loop.run_in_executor(
                    None,
                    lambda t=token, e=exchange, s=sym: self._smart.ltpData(e, s.split(":")[-1], str(t))
                )
                if resp and resp.get("status"):
                    results[sym] = float(resp["data"]["ltp"])
            except Exception as e:
                logger.warning(f"get_ltp failed for {sym}: {e}")
        return results

    async def fetch_historical(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "minute",
    ) -> pd.DataFrame:
        loop = asyncio.get_event_loop()
        token = self.get_instrument_token(symbol)
        exchange = "NFO" if ("CE" in symbol or "PE" in symbol) else "NSE"
        ao_interval = self.INTERVAL_MAP.get(interval, "ONE_MINUTE")

        params = {
            "exchange": exchange,
            "symboltoken": str(token),
            "interval": ao_interval,
            "fromdate": datetime.combine(start, datetime.min.time()).strftime("%Y-%m-%d %H:%M"),
            "todate": datetime.combine(end, datetime.max.time().replace(microsecond=0)).strftime("%Y-%m-%d %H:%M"),
        }
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._smart.getCandleData(params)
            )
            if not resp.get("status") or not resp.get("data"):
                return pd.DataFrame()

            rows = []
            for candle in resp["data"]:
                # Format: [timestamp, open, high, low, close, volume]
                rows.append({
                    "timestamp": pd.to_datetime(candle[0], utc=True),
                    "open": float(candle[1]),
                    "high": float(candle[2]),
                    "low": float(candle[3]),
                    "close": float(candle[4]),
                    "volume": int(candle[5]),
                    "symbol": symbol,
                })
            return pd.DataFrame(rows)
        except Exception as e:
            logger.error(f"AngelOne fetch_historical failed for {symbol}: {e}")
            return pd.DataFrame()

    async def get_option_chain(self, underlying: str, expiry: date) -> pd.DataFrame:
        # Angel One doesn't have a single option chain endpoint in SmartAPI v1
        # Workaround: fetch from NSE directly or use scrip master
        logger.warning("get_option_chain: Angel One requires scrip master lookup.")
        return pd.DataFrame()

    async def get_expiries(self, underlying: str) -> List[date]:
        logger.warning("get_expiries not natively supported by Angel One SmartAPI.")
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
        clean_sym = symbol.split(":")[-1]
        exchange = "NFO" if ("CE" in symbol or "PE" in symbol) else "NSE"
        token = str(self.get_instrument_token(symbol) or "")

        order_params = {
            "variety": "NORMAL",
            "tradingsymbol": clean_sym,
            "symboltoken": token,
            "transactiontype": transaction_type,
            "exchange": exchange,
            "ordertype": "MARKET" if order_type == "MARKET" else "LIMIT",
            "producttype": {"MIS": "INTRADAY", "NRML": "CARRYFORWARD", "CNC": "DELIVERY"}.get(product, "INTRADAY"),
            "duration": "DAY",
            "price": str(price) if order_type == "LIMIT" else "0",
            "squareoff": "0",
            "stoploss": "0",
            "quantity": str(quantity),
        }
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._smart.placeOrder(order_params)
            )
            if resp.get("status"):
                order_id = resp["data"]["orderid"]
                logger.info(f"AngelOne order placed: {order_id}")
                return {"order_id": str(order_id), "status": "PENDING", "raw": resp}
            raise RuntimeError(f"AngelOne place_order failed: {resp.get('message')}")
        except Exception as e:
            logger.error(f"AngelOne place_order failed: {e}")
            raise

    async def get_order_status(self, order_id: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(None, lambda: self._smart.orderBook())
            if resp.get("status") and resp.get("data"):
                for o in resp["data"]:
                    if str(o.get("orderid")) == order_id:
                        status = o.get("status", "UNKNOWN").upper()
                        return {
                            "order_id": order_id,
                            "status": status,
                            "filled_qty": int(o.get("filledshares", 0)),
                            "avg_price": float(o.get("averageprice", 0)),
                            "raw": o,
                        }
            return {"order_id": order_id, "status": "UNKNOWN", "raw": {}}
        except Exception as e:
            logger.error(f"get_order_status failed: {e}")
            raise

    async def cancel_order(self, order_id: str) -> bool:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._smart.cancelOrder(order_id, "NORMAL")
            )
            return bool(resp.get("status"))
        except Exception as e:
            logger.error(f"cancel_order failed: {e}")
            return False

    async def get_positions(self) -> List[Dict[str, Any]]:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(None, lambda: self._smart.position())
            return resp.get("data") or []
        except Exception as e:
            logger.error(f"get_positions failed: {e}")
            return []

    async def subscribe_ticks(
        self,
        symbols: List[str],
        on_tick: Callable,
        on_connect: Optional[Callable] = None,
        on_disconnect: Optional[Callable] = None,
        on_error: Optional[Callable] = None,
    ):
        if SmartWebSocketV2 is None:
            raise RuntimeError("SmartApi WebSocket not available.")

        loop = asyncio.get_event_loop()
        correlation_id = "algo_trader"

        token_list = []
        for sym in symbols:
            token = self.get_instrument_token(sym)
            if token:
                exchange_type = 2 if ("CE" in sym or "PE" in sym) else 1
                token_list.append({
                    "exchangeType": exchange_type,
                    "tokens": [str(token)],
                })

        def _on_data(ws, message):
            try:
                if isinstance(message, str):
                    message = json.loads(message)
                sym = self._token_map.get(str(message.get("token", "")), "")
                tick = Tick(
                    symbol=sym,
                    ltp=float(message.get("last_traded_price", 0)) / 100.0,  # paise → rupees
                    volume=int(message.get("volume_trade_for_the_day", 0)),
                    timestamp=time.time(),
                    oi=int(message.get("open_interest", 0)),
                )
                asyncio.run_coroutine_threadsafe(on_tick(tick), loop)
            except Exception as e:
                logger.error(f"AngelOne tick parse error: {e}")

        def _on_open(ws):
            logger.info("AngelOne WebSocket connected.")
            ws.subscribe(correlation_id, 3, token_list)  # mode 3 = SNAP_QUOTE
            if on_connect:
                asyncio.run_coroutine_threadsafe(on_connect(), loop)

        def _on_error_cb(ws, error):
            logger.error(f"AngelOne WebSocket error: {error}")
            if on_error:
                asyncio.run_coroutine_threadsafe(on_error(error, ""), loop)

        def _on_close(ws):
            logger.warning("AngelOne WebSocket closed.")
            if on_disconnect:
                asyncio.run_coroutine_threadsafe(on_disconnect(1000, "closed"), loop)

        sws = SmartWebSocketV2(
            auth_token=self._auth_token,
            api_key=self._cfg["api_key"],
            client_code=self._cfg["client_id"],
            feed_token=self._feed_token,
        )
        sws.on_open = _on_open
        sws.on_data = _on_data
        sws.on_error = _on_error_cb
        sws.on_close = _on_close

        self._ws = sws
        t = threading.Thread(target=sws.connect, daemon=True)
        t.start()
        while t.is_alive():
            await asyncio.sleep(1)

    def format_option_symbol(self, underlying: str, expiry: date, strike: int, option_type: str) -> str:
        """
        Angel One format: NFO:NIFTY24JAN18000CE
        (same pattern as Zerodha for NSE options)
        """
        mon = expiry.strftime("%b").upper()
        yy = expiry.strftime("%y")
        return f"NFO:{underlying}{yy}{mon}{strike}{option_type}"

    def get_instrument_token(self, symbol: str) -> Optional[int]:
        clean = symbol.split(":")[-1]
        return self._scrip_map.get(symbol) or self._scrip_map.get(clean)
