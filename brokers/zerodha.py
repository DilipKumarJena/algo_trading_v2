"""
Zerodha Kite Connect broker adapter.
Requires: kiteconnect>=4.2.0
"""

import asyncio
import json
import threading
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from core.broker_base import BrokerBase, register_broker
from core.logger import get_logger
from core.ohlc_aggregator import Tick

logger = get_logger("broker.zerodha")

try:
    from kiteconnect import KiteConnect, KiteTicker
except ImportError:
    KiteConnect = None
    KiteTicker = None
    logger.warning("kiteconnect not installed. Install with: pip install kiteconnect")


@register_broker("zerodha")
class ZerodhaAdapter(BrokerBase):
    """
    Zerodha Kite Connect adapter.

    Authentication flow:
    1. Generate request_token via browser login (one-time manual step)
    2. Exchange for access_token (stored in config)
    3. access_token is valid until next trading day

    Config keys required:
        api_key, api_secret, access_token
    """

    INTERVAL_MAP = {
        "minute": "minute",
        "3minute": "3minute",
        "5minute": "5minute",
        "10minute": "10minute",
        "15minute": "15minute",
        "30minute": "30minute",
        "60minute": "60minute",
        "day": "day",
    }

    def __init__(self, config: Dict[str, Any]):
        self._cfg = config
        self._kite: Optional["KiteConnect"] = None
        self._ticker: Optional["KiteTicker"] = None
        self._instrument_map: Dict[str, int] = {}   # symbol → instrument_token
        self._token_map: Dict[int, str] = {}         # instrument_token → symbol
        self._instruments_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> bool:
        if KiteConnect is None:
            raise RuntimeError("kiteconnect package not installed.")
        loop = asyncio.get_event_loop()
        try:
            self._kite = KiteConnect(api_key=self._cfg["api_key"])
            self._kite.set_access_token(self._cfg["access_token"])
            # Validate session
            profile = await loop.run_in_executor(None, self._kite.profile)
            logger.info(f"Zerodha connected: {profile.get('user_name', 'unknown')}")
            await self._load_instruments(loop)
            return True
        except Exception as e:
            logger.error(f"Zerodha connect failed: {e}")
            return False

    async def _load_instruments(self, loop):
        """Download & cache full instrument list for symbol lookup."""
        instruments = await loop.run_in_executor(None, self._kite.instruments)
        self._instruments_df = pd.DataFrame(instruments)
        # Build lookup maps
        for row in instruments:
            sym = row["tradingsymbol"]
            token = row["instrument_token"]
            exchange = row.get("exchange", "")
            full_sym = f"{exchange}:{sym}"
            self._instrument_map[full_sym] = token
            self._instrument_map[sym] = token
            self._token_map[token] = full_sym
        logger.info(f"Loaded {len(instruments)} Zerodha instruments.")

    async def disconnect(self):
        if self._ticker:
            self._ticker.close()
        logger.info("Zerodha disconnected.")

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    async def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(None, self._kite.ltp, symbols)
            return {sym: data["last_price"] for sym, data in resp.items()}
        except Exception as e:
            logger.error(f"get_ltp failed: {e}")
            return {}

    async def fetch_historical(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "minute",
    ) -> pd.DataFrame:
        loop = asyncio.get_event_loop()
        token = self.get_instrument_token(symbol)
        if token is None:
            logger.error(f"No instrument token for {symbol}")
            return pd.DataFrame()

        kite_interval = self.INTERVAL_MAP.get(interval, "minute")
        try:
            data = await loop.run_in_executor(
                None,
                lambda: self._kite.historical_data(
                    instrument_token=token,
                    from_date=datetime.combine(start, datetime.min.time()),
                    to_date=datetime.combine(end, datetime.max.time().replace(microsecond=0)),
                    interval=kite_interval,
                    continuous=False,
                    oi=True,
                ),
            )
            if not data:
                return pd.DataFrame()
            df = pd.DataFrame(data)
            df.rename(columns={"date": "timestamp"}, inplace=True)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df["symbol"] = symbol
            return df[["symbol", "timestamp", "open", "high", "low", "close", "volume", "oi"]]
        except Exception as e:
            logger.error(f"fetch_historical failed for {symbol}: {e}")
            return pd.DataFrame()

    async def get_option_chain(self, underlying: str, expiry: date) -> pd.DataFrame:
        """Build option chain from instruments list (no separate API call needed)."""
        if self._instruments_df is None:
            return pd.DataFrame()
        df = self._instruments_df
        # Filter to options for this underlying and expiry
        mask = (
            (df["name"] == underlying) &
            (df["instrument_type"].isin(["CE", "PE"])) &
            (df["expiry"] == pd.Timestamp(expiry))
        )
        opts = df[mask].copy()
        if opts.empty:
            return pd.DataFrame()

        symbols = [f"NFO:{row['tradingsymbol']}" for _, row in opts.iterrows()]
        ltps = await self.get_ltp(symbols)

        rows = []
        for _, row in opts.iterrows():
            sym = f"NFO:{row['tradingsymbol']}"
            ltp = ltps.get(sym, 0.0)
            rows.append({
                "strike": row["strike"],
                "option_type": row["instrument_type"],
                "tradingsymbol": row["tradingsymbol"],
                "ltp": ltp,
                "expiry": expiry,
            })
        return pd.DataFrame(rows)

    async def get_expiries(self, underlying: str) -> List[date]:
        if self._instruments_df is None:
            return []
        df = self._instruments_df
        mask = (df["name"] == underlying) & (df["instrument_type"].isin(["CE", "PE"]))
        expiries = sorted(df[mask]["expiry"].dropna().unique())
        today = date.today()
        return [e.date() if hasattr(e, "date") else e for e in expiries if (e.date() if hasattr(e, "date") else e) >= today]

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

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
        try:
            kite_tx = (
                self._kite.TRANSACTION_TYPE_BUY
                if transaction_type == "BUY"
                else self._kite.TRANSACTION_TYPE_SELL
            )
            kite_otype = (
                self._kite.ORDER_TYPE_MARKET
                if order_type == "MARKET"
                else self._kite.ORDER_TYPE_LIMIT
            )
            kite_product = {
                "MIS": self._kite.PRODUCT_MIS,
                "NRML": self._kite.PRODUCT_NRML,
                "CNC": self._kite.PRODUCT_CNC,
            }.get(product, self._kite.PRODUCT_MIS)

            # Strip exchange prefix for order placement
            clean_sym = symbol.split(":")[-1] if ":" in symbol else symbol
            exchange = "NFO" if symbol.startswith("NFO:") else "NSE"

            order_id = await loop.run_in_executor(
                None,
                lambda: self._kite.place_order(
                    tradingsymbol=clean_sym,
                    exchange=exchange,
                    transaction_type=kite_tx,
                    quantity=quantity,
                    order_type=kite_otype,
                    product=kite_product,
                    price=price if order_type == "LIMIT" else None,
                    tag=tag[:20] if tag else None,
                    variety=self._kite.VARIETY_REGULAR,
                ),
            )
            logger.info(f"Zerodha order placed: {order_id} {transaction_type} {symbol} qty={quantity}")
            return {"order_id": str(order_id), "status": "PENDING", "raw": order_id}
        except Exception as e:
            logger.error(f"place_order failed {symbol}: {e}")
            raise

    async def get_order_status(self, order_id: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        try:
            orders = await loop.run_in_executor(None, self._kite.orders)
            for o in orders:
                if str(o["order_id"]) == order_id:
                    return {
                        "order_id": order_id,
                        "status": o["status"],
                        "filled_qty": o.get("filled_quantity", 0),
                        "avg_price": o.get("average_price", 0.0),
                        "raw": o,
                    }
            return {"order_id": order_id, "status": "UNKNOWN", "raw": {}}
        except Exception as e:
            logger.error(f"get_order_status failed: {e}")
            raise

    async def cancel_order(self, order_id: str) -> bool:
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(
                None,
                lambda: self._kite.cancel_order(
                    variety=self._kite.VARIETY_REGULAR,
                    order_id=order_id
                )
            )
            return True
        except Exception as e:
            logger.error(f"cancel_order failed {order_id}: {e}")
            return False

    async def get_positions(self) -> List[Dict[str, Any]]:
        loop = asyncio.get_event_loop()
        try:
            pos = await loop.run_in_executor(None, self._kite.positions)
            return pos.get("day", [])
        except Exception as e:
            logger.error(f"get_positions failed: {e}")
            return []

    # ------------------------------------------------------------------
    # WebSocket
    # ------------------------------------------------------------------

    async def subscribe_ticks(
        self,
        symbols: List[str],
        on_tick: Callable,
        on_connect: Optional[Callable] = None,
        on_disconnect: Optional[Callable] = None,
        on_error: Optional[Callable] = None,
    ):
        """
        Runs KiteTicker in a background thread.
        Bridges callbacks into asyncio via call_soon_threadsafe.
        """
        if KiteTicker is None:
            raise RuntimeError("kiteconnect not installed.")

        loop = asyncio.get_event_loop()
        tokens = [self.get_instrument_token(s) for s in symbols]
        tokens = [t for t in tokens if t is not None]

        ticker = KiteTicker(
            api_key=self._cfg["api_key"],
            access_token=self._cfg["access_token"],
        )
        self._ticker = ticker

        def _on_ticks(ws, raw_ticks):
            for rt in raw_ticks:
                tick = Tick(
                    symbol=self._token_map.get(rt["instrument_token"], str(rt["instrument_token"])),
                    ltp=rt.get("last_price", 0.0),
                    volume=rt.get("volume_traded", 0),
                    timestamp=rt.get("exchange_timestamp", datetime.utcnow()).timestamp()
                    if hasattr(rt.get("exchange_timestamp", None), "timestamp")
                    else rt.get("timestamp", datetime.utcnow()).timestamp(),
                    oi=rt.get("oi", 0),
                    bid=rt.get("depth", {}).get("buy", [{}])[0].get("price", 0.0),
                    ask=rt.get("depth", {}).get("sell", [{}])[0].get("price", 0.0),
                )
                asyncio.run_coroutine_threadsafe(on_tick(tick), loop)

        def _on_connect(ws, response):
            logger.info(f"KiteTicker connected. Subscribing {len(tokens)} instruments.")
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_FULL, tokens)
            if on_connect:
                asyncio.run_coroutine_threadsafe(on_connect(), loop)

        def _on_close(ws, code, reason):
            logger.warning(f"KiteTicker closed: code={code} reason={reason}")
            if on_disconnect:
                asyncio.run_coroutine_threadsafe(on_disconnect(code, reason), loop)

        def _on_error(ws, code, reason):
            logger.error(f"KiteTicker error: code={code} reason={reason}")
            if on_error:
                asyncio.run_coroutine_threadsafe(on_error(code, reason), loop)

        def _on_reconnect(ws, attempt, delay):
            logger.warning(f"KiteTicker reconnecting (attempt {attempt}, delay {delay}s)")

        ticker.on_ticks = _on_ticks
        ticker.on_connect = _on_connect
        ticker.on_close = _on_close
        ticker.on_error = _on_error
        ticker.on_reconnect = _on_reconnect

        # Run ticker in daemon thread (non-blocking for asyncio)
        t = threading.Thread(
            target=ticker.connect,
            kwargs={"threaded": True, "disable_ssl_verification": False},
            daemon=True,
        )
        t.start()
        logger.info("KiteTicker thread started.")

        # Keep coroutine alive while ticker runs
        while t.is_alive():
            await asyncio.sleep(1)

    # ------------------------------------------------------------------
    # Symbol helpers
    # ------------------------------------------------------------------

    def format_option_symbol(
        self,
        underlying: str,
        expiry: date,
        strike: int,
        option_type: str,
    ) -> str:
        """
        Zerodha format: NFO:NIFTY24JAN18000CE
        Pattern: <UNDERLYING><YY><MON><STRIKE><CE/PE>
        """
        mon = expiry.strftime("%b").upper()   # JAN, FEB, ...
        yy = expiry.strftime("%y")            # 24, 25, ...
        return f"NFO:{underlying}{yy}{mon}{strike}{option_type}"

    def get_instrument_token(self, symbol: str) -> Optional[int]:
        return self._instrument_map.get(symbol) or self._instrument_map.get(symbol.split(":")[-1])
