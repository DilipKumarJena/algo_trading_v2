"""
Fyers broker adapter.
Requires: fyers-apiv3>=3.0.0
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

logger = get_logger("broker.fyers")

try:
    from fyers_apiv3 import fyersModel
    from fyers_apiv3.FyersWebsocket import data_ws
except ImportError:
    fyersModel = None
    data_ws = None
    logger.warning("fyers-apiv3 not installed. Install: pip install fyers-apiv3")


@register_broker("fyers")
class FyersAdapter(BrokerBase):
    """
    Fyers API v3 adapter.

    Config keys:
        client_id, secret_key, access_token
    """

    INTERVAL_MAP = {
        "minute": "1",
        "2minute": "2",
        "3minute": "3",
        "5minute": "5",
        "10minute": "10",
        "15minute": "15",
        "20minute": "20",
        "30minute": "30",
        "60minute": "60",
        "120minute": "120",
        "240minute": "240",
        "day": "D",
        "week": "W",
        "month": "M",
    }

    def __init__(self, config: Dict[str, Any]):
        self._cfg = config
        self._fyers: Optional[Any] = None
        self._ws: Optional[Any] = None

    async def connect(self) -> bool:
        if fyersModel is None:
            raise RuntimeError("fyers-apiv3 not installed.")
        try:
            self._fyers = fyersModel.FyersModel(
                client_id=self._cfg["client_id"],
                token=self._cfg["access_token"],
                log_path="logs/",
                is_async=False,
            )
            loop = asyncio.get_event_loop()
            resp = await loop.run_in_executor(None, self._fyers.get_profile)
            if resp.get("code") == 200:
                logger.info(f"Fyers connected: {resp.get('data', {}).get('name', 'unknown')}")
                return True
            raise RuntimeError(f"Fyers auth failed: {resp.get('message')}")
        except Exception as e:
            logger.error(f"Fyers connect failed: {e}")
            return False

    async def disconnect(self):
        if self._ws:
            try:
                self._ws.close_connection()
            except Exception:
                pass
        logger.info("Fyers disconnected.")

    async def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        loop = asyncio.get_event_loop()
        try:
            # Fyers uses comma-joined symbols
            syms_str = ",".join(symbols)
            resp = await loop.run_in_executor(
                None, lambda: self._fyers.quotes({"symbols": syms_str})
            )
            results = {}
            if resp.get("code") == 200:
                for item in resp.get("d", []):
                    sym = item.get("n", "")
                    ltp = item.get("v", {}).get("lp", 0.0)
                    results[sym] = float(ltp)
            return results
        except Exception as e:
            logger.error(f"Fyers get_ltp failed: {e}")
            return {}

    async def fetch_historical(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "minute",
    ) -> pd.DataFrame:
        loop = asyncio.get_event_loop()
        fyers_interval = self.INTERVAL_MAP.get(interval, "1")

        params = {
            "symbol": symbol,
            "resolution": fyers_interval,
            "date_format": "0",  # epoch
            "range_from": str(int(datetime.combine(start, datetime.min.time()).timestamp())),
            "range_to": str(int(datetime.combine(end, datetime.max.time().replace(microsecond=0)).timestamp())),
            "cont_flag": "1",
        }
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._fyers.history(params)
            )
            if resp.get("code") != 200 or not resp.get("candles"):
                return pd.DataFrame()

            rows = []
            for c in resp["candles"]:
                # Fyers: [epoch, open, high, low, close, volume]
                rows.append({
                    "timestamp": pd.to_datetime(c[0], unit="s", utc=True),
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": int(c[5]),
                    "symbol": symbol,
                })
            return pd.DataFrame(rows)
        except Exception as e:
            logger.error(f"Fyers fetch_historical failed for {symbol}: {e}")
            return pd.DataFrame()

    async def get_option_chain(self, underlying: str, expiry: date) -> pd.DataFrame:
        loop = asyncio.get_event_loop()
        try:
            params = {
                "symbol": f"NSE:{underlying}-INDEX",
                "strikecount": 20,
                "timestamp": "",
            }
            resp = await loop.run_in_executor(
                None, lambda: self._fyers.optionchain(params)
            )
            if resp.get("code") != 200:
                return pd.DataFrame()
            # Parse Fyers option chain response
            rows = []
            for item in resp.get("data", {}).get("optionsChain", []):
                rows.append({
                    "strike": item.get("strike_price"),
                    "ce_ltp": item.get("call_options", {}).get("ltp", 0),
                    "pe_ltp": item.get("put_options", {}).get("ltp", 0),
                    "ce_oi": item.get("call_options", {}).get("oi", 0),
                    "pe_oi": item.get("put_options", {}).get("oi", 0),
                })
            return pd.DataFrame(rows)
        except Exception as e:
            logger.error(f"Fyers get_option_chain failed: {e}")
            return pd.DataFrame()

    async def get_expiries(self, underlying: str) -> List[date]:
        # Fyers: expiry list is embedded in option chain response
        # Not trivially exposed; return placeholder
        logger.warning("get_expiries: implement via option chain for Fyers.")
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
        fyers_type = 1 if transaction_type == "BUY" else -1  # 1=BUY, -1=SELL
        fyers_order_type = 2 if order_type == "MARKET" else 1  # 1=LIMIT, 2=MARKET
        fyers_product = {"MIS": "INTRADAY", "NRML": "MARGIN", "CNC": "CNC"}.get(product, "INTRADAY")

        order_data = {
            "symbol": symbol,
            "qty": quantity,
            "type": fyers_order_type,
            "side": fyers_type,
            "productType": fyers_product,
            "limitPrice": price if order_type == "LIMIT" else 0,
            "stopPrice": 0,
            "validity": "DAY",
            "disclosedQty": 0,
            "offlineOrder": False,
            "orderTag": tag[:20] if tag else "algotrader",
        }
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._fyers.place_order(order_data)
            )
            if resp.get("code") == 200:
                order_id = resp.get("id", "")
                logger.info(f"Fyers order placed: {order_id}")
                return {"order_id": str(order_id), "status": "PENDING", "raw": resp}
            raise RuntimeError(f"Fyers place_order failed: {resp.get('message')}")
        except Exception as e:
            logger.error(f"Fyers place_order failed: {e}")
            raise

    async def get_order_status(self, order_id: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._fyers.orderbook()
            )
            if resp.get("code") == 200:
                for o in resp.get("orderBook", []):
                    if str(o.get("id")) == order_id:
                        status_map = {2: "PENDING", 4: "COMPLETE", 5: "CANCELLED", 6: "REJECTED"}
                        return {
                            "order_id": order_id,
                            "status": status_map.get(o.get("status"), "UNKNOWN"),
                            "filled_qty": o.get("filledQty", 0),
                            "avg_price": o.get("tradedPrice", 0.0),
                            "raw": o,
                        }
            return {"order_id": order_id, "status": "UNKNOWN", "raw": {}}
        except Exception as e:
            logger.error(f"Fyers get_order_status failed: {e}")
            raise

    async def cancel_order(self, order_id: str) -> bool:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(
                None, lambda: self._fyers.cancel_order({"id": order_id})
            )
            return resp.get("code") == 200
        except Exception as e:
            logger.error(f"Fyers cancel_order failed: {e}")
            return False

    async def get_positions(self) -> List[Dict[str, Any]]:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(None, lambda: self._fyers.positions())
            return resp.get("netPositions") or []
        except Exception as e:
            logger.error(f"Fyers get_positions failed: {e}")
            return []

    async def subscribe_ticks(
        self,
        symbols: List[str],
        on_tick: Callable,
        on_connect: Optional[Callable] = None,
        on_disconnect: Optional[Callable] = None,
        on_error: Optional[Callable] = None,
    ):
        if data_ws is None:
            raise RuntimeError("Fyers WebSocket module not available.")

        loop = asyncio.get_event_loop()

        def _on_message(message):
            try:
                sym = message.get("symbol", "")
                tick = Tick(
                    symbol=sym,
                    ltp=float(message.get("ltp", 0.0)),
                    volume=int(message.get("vol_traded_today", 0)),
                    timestamp=float(message.get("timestamp", time.time())),
                    oi=int(message.get("oi", 0)),
                    bid=float(message.get("bid_price", 0.0)),
                    ask=float(message.get("ask_price", 0.0)),
                )
                asyncio.run_coroutine_threadsafe(on_tick(tick), loop)
            except Exception as e:
                logger.error(f"Fyers tick parse error: {e}")

        def _on_open():
            logger.info("Fyers WebSocket connected.")
            if on_connect:
                asyncio.run_coroutine_threadsafe(on_connect(), loop)

        def _on_error(msg):
            logger.error(f"Fyers WebSocket error: {msg}")
            if on_error:
                asyncio.run_coroutine_threadsafe(on_error(msg, ""), loop)

        def _on_close():
            logger.warning("Fyers WebSocket closed.")
            if on_disconnect:
                asyncio.run_coroutine_threadsafe(on_disconnect(1000, "closed"), loop)

        ws = data_ws.FyersDataSocket(
            access_token=f"{self._cfg['client_id']}:{self._cfg['access_token']}",
            log_path="logs/",
            litemode=False,
            write_to_file=False,
            reconnect=True,
            on_connect=_on_open,
            on_close=_on_close,
            on_error=_on_error,
            on_message=_on_message,
        )
        ws.subscribe(symbols=symbols, data_type="SymbolUpdate")
        self._ws = ws

        t = threading.Thread(target=ws.keep_running, daemon=True)
        t.start()
        while t.is_alive():
            await asyncio.sleep(1)

    def format_option_symbol(self, underlying: str, expiry: date, strike: int, option_type: str) -> str:
        """
        Fyers format: NSE:NIFTY24JAN18000CE
        """
        mon = expiry.strftime("%b").upper()
        yy = expiry.strftime("%y")
        return f"NSE:{underlying}{yy}{mon}{strike}{option_type}"

    def get_instrument_token(self, symbol: str) -> Optional[int]:
        # Fyers uses symbol strings directly, not tokens
        return None
