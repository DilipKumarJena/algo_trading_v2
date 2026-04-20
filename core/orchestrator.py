"""
Trading Orchestrator (v2 - Production Grade)
=============================================
Wires all system components:

  broker → websocket → validator → aggregator → regime_detector
       → strategy → risk_engine → position_sizer → order_engine
                              ↓
                        reconciler (background)
                              ↓
                     performance_analytics
"""

import asyncio
from datetime import date, timedelta
from typing import Optional

from core.broker_base import get_broker
from core.config_loader import ConfigLoader
from core.data_validator import ValidationStats
from core.historical_loader import HistoricalLoader
from core.logger import get_logger
from core.ohlc_aggregator import OHLCAggregator
from core.options_selector import OptionsSelector
from core.order_engine import OrderExecutionEngine
from core.performance import PerformanceAnalytics
from core.reconciler import PositionReconciler
from core.regime_detector import RegimeDetector, Regime
from core.risk_engine import RiskEngine
from core.position_sizer import PositionSizer
from core.websocket_handler import WebSocketHandler
from strategies.breakout_strategy import BreakoutStrategy, Signal, StrategySignal

logger = get_logger("orchestrator")


class TradingOrchestrator:
    def __init__(self, broker_name, instrument, mode, config: ConfigLoader):
        self._broker_name = broker_name
        self._instrument = instrument
        self._mode = mode
        self._config = config
        self._cfg = config._config

        self._broker = None
        self._aggregator: Optional[OHLCAggregator] = None
        self._ws_handler: Optional[WebSocketHandler] = None
        self._strategy: Optional[BreakoutStrategy] = None
        self._order_engine: Optional[OrderExecutionEngine] = None
        self._hist_loader: Optional[HistoricalLoader] = None
        self._options_selector: Optional[OptionsSelector] = None
        self._risk_engine: Optional[RiskEngine] = None
        self._reconciler: Optional[PositionReconciler] = None
        self._regime_detector: Optional[RegimeDetector] = None
        self._performance: Optional[PerformanceAnalytics] = None
        self._position_sizer: Optional[PositionSizer] = None
        self._validator_stats = ValidationStats()

        self._underlying_symbol = self._resolve_underlying_symbol(broker_name, instrument)

    def _resolve_underlying_symbol(self, broker, instrument):
        symbol_map = {
            "zerodha":  {"NIFTY": "NSE:NIFTY 50", "BANKNIFTY": "NSE:NIFTY BANK", "FINNIFTY": "NSE:NIFTY FIN SERVICE"},
            "angelone": {"NIFTY": "NSE:NIFTY50",  "BANKNIFTY": "NSE:BANKNIFTY",  "FINNIFTY": "NSE:FINNIFTY"},
            "fyers":    {"NIFTY": "NSE:NIFTY50-INDEX", "BANKNIFTY": "NSE:NIFTYBANK-INDEX", "FINNIFTY": "NSE:FINNIFTY-INDEX"},
            "upstox":   {"NIFTY": "NSE_INDEX|Nifty 50", "BANKNIFTY": "NSE_INDEX|Nifty Bank", "FINNIFTY": "NSE_INDEX|Nifty Fin Service"},
        }
        return symbol_map.get(broker, {}).get(instrument, instrument)

    async def pre_open(self):
        logger.info("pre_open: initialising all components...")

        broker_cfg = self._config.get_broker_config(self._broker_name)
        self._broker = get_broker(self._broker_name, broker_cfg)
        if not await self._broker.connect():
            raise RuntimeError(f"Failed to connect to broker: {self._broker_name}")

        self._risk_engine = RiskEngine(self._cfg)

        storage_fmt = self._config.data.get("storage_format", "csv")
        data_dir = self._config.data.get("candle_dir", "data/candles")
        self._aggregator = OHLCAggregator(data_dir=data_dir, storage_format=storage_fmt)

        self._regime_detector = RegimeDetector(self._cfg)
        self._strategy = BreakoutStrategy(self._cfg)
        self._options_selector = OptionsSelector(self._broker, self._cfg)
        self._performance = PerformanceAnalytics()
        self._position_sizer = PositionSizer(self._cfg)

        exec_cfg = dict(self._cfg)
        if self._mode != "live":
            exec_cfg.setdefault("trading", {})["dry_run"] = True
        self._order_engine = OrderExecutionEngine(
            broker=self._broker,
            options_selector=self._options_selector,
            config=exec_cfg,
            risk_engine=self._risk_engine,
            position_sizer=self._position_sizer,
            performance=self._performance,
        )

        self._reconciler = PositionReconciler(self._broker, self._cfg)
        self._reconciler.set_signal_callback(self._order_engine.emergency_exit)

        self._hist_loader = HistoricalLoader(self._broker)
        await self._warm_up_strategy()

        # Pipeline: aggregator → validated → regime → strategy → order
        self._aggregator.subscribe(self._on_candle_complete)
        self._strategy.subscribe(self._order_engine.on_signal)

        self._ws_handler = WebSocketHandler(
            broker=self._broker,
            aggregator=self._aggregator,
            symbols=[self._underlying_symbol],
        )
        self._ws_handler.set_tick_validator(self._validator_stats.check_tick)

        logger.info("pre_open: all components ready.")

    async def run(self, stop_event: asyncio.Event):
        if self._ws_handler is None:
            raise RuntimeError("pre_open() must be called before run()")
        logger.info(f"run: starting live feed for {self._underlying_symbol}")

        ws_task = asyncio.create_task(self._ws_handler.run(stop_event))
        reconciler_task = asyncio.create_task(self._reconciler.run(stop_event))
        monitor_task = asyncio.create_task(self._monitor_loop(stop_event))

        try:
            await asyncio.gather(ws_task, reconciler_task, monitor_task)
        except asyncio.CancelledError:
            logger.info("run: cancelled.")
        finally:
            for task in (ws_task, reconciler_task, monitor_task):
                task.cancel()

    async def post_close(self):
        logger.info("post_close: closing market session.")
        if self._aggregator:
            await self._aggregator.force_close_all()
        if self._order_engine:
            await self._order_engine.cancel_all_pending()
        if self._broker:
            await self._broker.disconnect()
        if self._performance:
            logger.info(f"SESSION SUMMARY: {self._performance.summary()}")
        if self._risk_engine:
            logger.info(f"RISK SUMMARY: {self._risk_engine.summary()}")
        if self._validator_stats:
            logger.info(f"VALIDATION STATS: {self._validator_stats.summary()}")
        logger.info("post_close: complete.")

    async def force_exit(self):
        if self._order_engine:
            from datetime import timezone
            from datetime import datetime as dt
            await self._order_engine.on_signal(StrategySignal(
                signal=Signal.EXIT_ALL,
                timestamp=dt.now(tz=timezone.utc),
                underlying=self._instrument,
                ltp=0.0,
                reason="Scheduled market close (15:25 IST)",
            ))

    async def _on_candle_complete(self, candle):
        from core.data_validator import validate_candle
        if not validate_candle(candle):
            logger.warning(f"Dropping invalid candle: {candle.symbol} {candle.timestamp}")
            return
        if self._regime_detector:
            regime = self._regime_detector.update(candle)
            if regime == Regime.VOLATILE:
                logger.warning("Market regime: VOLATILE. Conservative sizing applies.")
        if self._strategy:
            await self._strategy.on_candle(candle)

    async def _warm_up_strategy(self):
        try:
            end = date.today()
            start = end - timedelta(days=30)
            logger.info(f"Warming up strategy with {start} → {end} history...")
            df = await self._hist_loader.load(self._underlying_symbol, start, end, force_refresh=False)
            if not df.empty:
                self._strategy.on_historical_data(df)
                if self._regime_detector:
                    import pandas as pd
                    from core.ohlc_aggregator import Candle as C
                    for _, row in df.iterrows():
                        try:
                            c = C(
                                symbol=row.get("symbol", self._instrument),
                                timestamp=pd.to_datetime(row["timestamp"]),
                                open=float(row["open"]), high=float(row["high"]),
                                low=float(row["low"]), close=float(row["close"]),
                                volume=int(row.get("volume", 0)), oi=int(row.get("oi", 0)),
                                is_complete=True,
                            )
                            self._regime_detector.update(c)
                        except Exception:
                            pass
                logger.info(f"Warm-up complete: {len(df)} candles loaded.")
            else:
                logger.warning("No historical data for warm-up. Starting cold.")
        except Exception as e:
            logger.warning(f"Historical warm-up failed (non-fatal): {e}")

    async def _monitor_loop(self, stop_event: asyncio.Event):
        while not stop_event.is_set():
            try:
                await asyncio.sleep(60)
                if stop_event.is_set():
                    break
                ws_up = self._ws_handler.is_connected if self._ws_handler else False
                open_orders = len(self._order_engine.get_open_orders()) if self._order_engine else 0
                regime = self._regime_detector.current_regime if self._regime_detector else "N/A"
                kill = self._risk_engine.is_halted if self._risk_engine else False
                risk_sum = self._risk_engine.summary() if self._risk_engine else {}
                val_sum = self._validator_stats.summary()
                recon_sum = self._reconciler.summary if self._reconciler else {}
                logger.info(
                    f"HEALTH | WS={'UP' if ws_up else 'DOWN'} | "
                    f"OpenOrders={open_orders} | Regime={regime} | "
                    f"KillSwitch={kill} | "
                    f"DailyPnL=₹{risk_sum.get('realized_pnl', 0):+,.0f} | "
                    f"Trades={risk_sum.get('trade_count', 0)} | "
                    f"CandleReject={val_sum.get('candle_rejection_rate_pct', 0):.1f}% | "
                    f"KnownPos={recon_sum.get('known_positions', 0)}"
                )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Monitor loop error: {e}")
