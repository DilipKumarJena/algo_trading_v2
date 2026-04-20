"""
AlgoTrader India v2 - Complete Test Suite
Run: pytest tests/ -v --tb=short
"""

import asyncio
import math
import time
from datetime import date, datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd
import pytest

from core.ohlc_aggregator import Candle, OHLCAggregator, Tick
from core.options_selector import OptionsSelector
from core.scheduler import is_trading_day
from core.risk_engine import RiskEngine
from core.data_validator import validate_candle, validate_tick, ValidationStats
from core.reconciler import PositionReconciler, KnownPosition
from core.performance import PerformanceAnalytics
from core.regime_detector import RegimeDetector, Regime
from core.position_sizer import PositionSizer
from strategies.breakout_strategy import BreakoutStrategy, Signal


@pytest.fixture
def base_config():
    return {
        "trading": {"underlying": "NIFTY", "quantity": 50, "lot_size": 50,
                    "product": "MIS", "expiry_preference": "weekly", "atm_offset": 0,
                    "dry_run": True, "reconcile_interval": 5},
        "strategy": {"ema_short": 9, "ema_long": 21, "atr_period": 14,
                     "opening_range_candles": 15, "breakout_buffer": 0, "atr_multiplier": 0.5},
        "risk": {"max_daily_loss": 10000, "max_daily_trades": 6, "max_open_positions": 2,
                 "max_capital_at_risk": 50000, "max_loss_per_trade_pct": 50.0,
                 "max_drawdown": 15000, "consecutive_loss_limit": 3, "min_option_ltp": 5.0},
        "sizing": {"total_capital": 500000, "min_fraction": 0.01, "max_fraction": 0.05,
                   "kelly_divisor": 2.0, "max_single_trade_pct": 0.04,
                   "max_portfolio_heat_pct": 0.10, "reference_atr": 50.0,
                   "max_lots": 10, "min_lots": 1,
                   "default_win_rate": 0.50, "default_reward_risk": 1.5},
        "regime": {"ema_fast_period": 10, "ema_slow_period": 30,
                   "atr_period": 14, "trend_threshold": 0.002, "volatile_threshold": 0.005},
    }


@pytest.fixture
def mock_broker():
    broker = AsyncMock()
    broker.get_ltp = AsyncMock(return_value={"NSE:NIFTY 50": 22000.0})
    broker.fetch_historical = AsyncMock(return_value=pd.DataFrame())
    broker.get_expiries = AsyncMock(return_value=[date(2025, 1, 16), date(2025, 1, 23)])
    broker.place_order = AsyncMock(return_value={"order_id": "TEST123", "status": "PENDING"})
    broker.get_order_status = AsyncMock(return_value={
        "order_id": "TEST123", "status": "COMPLETE", "filled_qty": 50, "avg_price": 150.0})
    broker.cancel_order = AsyncMock(return_value=True)
    broker.get_positions = AsyncMock(return_value=[])
    broker.format_option_symbol = MagicMock(
        side_effect=lambda u, e, s, t: f"NFO:{u}{e.strftime('%y%b').upper()}{s}{t}")
    broker.get_instrument_token = MagicMock(return_value=12345)
    return broker


def make_candle(ts, close, symbol="NSE:NIFTY 50", high_off=10.0, low_off=10.0):
    return Candle(symbol=symbol, timestamp=ts, open=close-5,
                  high=close+high_off, low=close-low_off, close=close,
                  volume=1000, oi=50000, is_complete=True)


# ── Risk Engine ───────────────────────────────────────────────────────

class TestRiskEngine:
    def test_initial_allows_trade(self, base_config):
        e = RiskEngine(base_config)
        ok, reason = e.pre_trade_check(0, 100.0, 50)
        assert ok and reason == ""

    def test_kill_switch_blocks(self, base_config):
        e = RiskEngine(base_config)
        e.activate_kill_switch("test")
        ok, _ = e.pre_trade_check(0, 100.0, 50)
        assert not ok

    def test_daily_loss_activates_kill_switch(self, base_config):
        e = RiskEngine(base_config)
        # Simulate two large losses totalling >= 10000
        e.record_fill(100.0, 50)
        e.record_close(100.0, 0.0, 50)   # -5000
        e.record_fill(100.0, 50)
        e.record_close(100.0, 0.0, 50)   # -5000 more
        assert e.is_halted

    def test_max_positions_blocks(self, base_config):
        e = RiskEngine(base_config)
        ok, reason = e.pre_trade_check(2, 100.0, 50)
        assert not ok
        assert "max open positions" in reason.lower()

    def test_max_daily_trades_blocks(self, base_config):
        e = RiskEngine(base_config)
        for _ in range(6): e.record_fill(100.0, 50)
        ok, _ = e.pre_trade_check(0, 100.0, 50)
        assert not ok

    def test_consecutive_loss_circuit_breaker(self, base_config):
        e = RiskEngine(base_config)
        for _ in range(3):
            e.record_fill(100.0, 50)
            e.record_close(100.0, 50.0, 50)
        ok, reason = e.pre_trade_check(0, 100.0, 50)
        assert not ok
        assert "consecutive" in reason.lower()

    def test_stop_loss_triggers_at_50pct(self, base_config):
        e = RiskEngine(base_config)
        assert e.should_stop_loss(100.0, 49.0)
        assert not e.should_stop_loss(100.0, 51.0)

    def test_capital_at_risk_limit(self, base_config):
        e = RiskEngine(base_config)
        e._state.capital_at_risk = 48000.0
        ok, _ = e.pre_trade_check(0, 100.0, 50)  # 5000 new → 53000 > 50000
        assert not ok

    def test_deactivate_kill_switch(self, base_config):
        e = RiskEngine(base_config)
        e.activate_kill_switch("x")
        e.deactivate_kill_switch()
        assert not e.is_halted

    def test_daily_reset(self, base_config):
        e = RiskEngine(base_config)
        e._state.trade_count = 10
        e._state.date = date(1970, 1, 1)
        e._reset_if_new_day()
        assert e._state.trade_count == 0

    def test_summary_has_keys(self, base_config):
        s = RiskEngine(base_config).summary()
        for k in ["realized_pnl", "trade_count", "kill_switch_active"]:
            assert k in s


# ── Data Validator ────────────────────────────────────────────────────

class TestDataValidator:
    def _c(self): return make_candle(datetime.now(tz=timezone.utc), 22000.0)
    def _t(self): return Tick("NIFTY", 22000.0, 100, time.time())

    def test_valid_candle(self): assert validate_candle(self._c(), log=False)
    def test_none_candle(self): assert not validate_candle(None, log=False)
    def test_high_lt_low(self):
        c = self._c(); c.high = 21000.0; assert not validate_candle(c, log=False)
    def test_zero_price(self):
        c = self._c(); c.close = 0.0; assert not validate_candle(c, log=False)
    def test_open_outside_range(self):
        c = self._c(); c.open = 25000.0; assert not validate_candle(c, log=False)
    def test_close_outside_range(self):
        c = self._c(); c.close = 20000.0; assert not validate_candle(c, log=False)
    def test_negative_volume(self):
        c = self._c(); c.volume = -1; assert not validate_candle(c, log=False)
    def test_extreme_move(self):
        c = self._c(); c.high = 35000.0; assert not validate_candle(c, log=False)
    def test_future_candle(self):
        c = self._c(); c.timestamp = datetime(2099,1,1,tzinfo=timezone.utc)
        assert not validate_candle(c, log=False)
    def test_valid_tick(self): assert validate_tick(self._t(), log=False)
    def test_zero_ltp(self):
        t = self._t(); t.ltp = 0.0; assert not validate_tick(t, log=False)
    def test_future_tick(self):
        t = self._t(); t.timestamp = time.time() + 100; assert not validate_tick(t, log=False)
    def test_stale_tick(self):
        t = self._t(); t.timestamp = time.time() - 400; assert not validate_tick(t, log=False)
    def test_bid_gt_ask(self):
        t = self._t(); t.bid = 22100.0; t.ask = 22000.0; assert not validate_tick(t, log=False)
    def test_stats_counters(self):
        stats = ValidationStats()
        assert stats.check_candle(self._c())
        assert stats.candles_accepted == 1
        c2 = self._c(); c2.high = 18000.0
        assert not stats.check_candle(c2)
        assert stats.candles_rejected == 1


# ── Performance Analytics ─────────────────────────────────────────────

class TestPerformanceAnalytics:
    def _trade(self, a, entry, exit_, qty=50, min_held=30):
        now = datetime.now(tz=timezone.utc)
        a.record_trade("NFO:TEST", entry, exit_, qty,
                       now-timedelta(minutes=min_held), now, "CE")

    def test_single_win(self):
        a = PerformanceAnalytics(); self._trade(a, 100.0, 150.0)
        assert a.total_pnl() > 0 and a.win_rate() == 1.0

    def test_single_loss(self):
        a = PerformanceAnalytics(); self._trade(a, 100.0, 60.0)
        assert a.total_pnl() < 0 and a.win_rate() == 0.0

    def test_win_rate(self):
        a = PerformanceAnalytics()
        self._trade(a, 100.0, 150.0); self._trade(a, 100.0, 70.0); self._trade(a, 100.0, 130.0)
        assert abs(a.win_rate() - 2/3) < 0.01

    def test_profit_factor_gt_1_when_winning(self):
        a = PerformanceAnalytics()
        self._trade(a, 100.0, 200.0, qty=1); self._trade(a, 100.0, 50.0, qty=1)
        assert a.profit_factor() > 1.0

    def test_max_drawdown_zero_all_wins(self):
        a = PerformanceAnalytics()
        self._trade(a, 100.0, 150.0); self._trade(a, 100.0, 140.0)
        assert a.max_drawdown() == 0.0

    def test_consecutive_losses(self):
        a = PerformanceAnalytics()
        self._trade(a, 100.0, 50.0); self._trade(a, 100.0, 50.0)
        assert a.consecutive_losses() == 2 and a.consecutive_wins() == 0

    def test_summary_has_keys(self):
        a = PerformanceAnalytics(); self._trade(a, 100.0, 120.0)
        s = a.summary()
        for k in ["total_trades", "win_rate_pct", "sharpe_ratio",
                  "max_drawdown", "profit_factor"]:
            assert k in s


# ── Regime Detector ───────────────────────────────────────────────────

class TestRegimeDetector:
    def test_unknown_initially(self):
        assert RegimeDetector().current_regime == Regime.UNKNOWN

    def test_reset_clears_state(self):
        d = RegimeDetector()
        ts = datetime(2025,1,15,9,15,tzinfo=timezone.utc)
        for i in range(40):
            d.update(make_candle(ts+timedelta(minutes=i), 22000+i*10))
        d.reset()
        assert d.current_regime == Regime.UNKNOWN

    def test_state_has_ema_values_after_warmup(self):
        d = RegimeDetector()
        ts = datetime(2025,1,15,9,15,tzinfo=timezone.utc)
        for i in range(40):
            d.update(make_candle(ts+timedelta(minutes=i), 22000.0+math.sin(i)*5))
        if d.state:
            assert d.state.ema_fast > 0


# ── Position Sizer ────────────────────────────────────────────────────

class TestPositionSizer:
    def test_returns_at_least_one_lot(self, base_config):
        s = PositionSizer(base_config)
        assert s.compute_lots(0.55, 1.5, 50.0, 100.0) >= 1

    def test_negative_kelly_returns_min(self, base_config):
        s = PositionSizer(base_config)
        assert s.compute_lots(0.30, 0.5, 50.0, 100.0) >= 1

    def test_high_vol_reduces_size(self, base_config):
        s = PositionSizer(base_config)
        n = s.compute_lots(0.55, 1.5, 50.0, 100.0)
        hv = s.compute_lots(0.55, 1.5, 200.0, 100.0)
        assert hv <= n

    def test_portfolio_heat_blocks(self, base_config):
        s = PositionSizer(base_config)
        assert s.compute_lots(0.55, 1.5, 50.0, 100.0, open_exposure=60000.0) == 0

    def test_zero_premium_returns_zero(self, base_config):
        assert PositionSizer(base_config).compute_lots(0.55, 1.5, 50.0, 0.0) == 0

    def test_max_lots_cap(self, base_config):
        s = PositionSizer(base_config)
        assert s.compute_lots(0.99, 10.0, 1.0, 1.0) <= base_config["sizing"]["max_lots"]


# ── Reconciler ────────────────────────────────────────────────────────

class TestReconciler:
    @pytest.mark.asyncio
    async def test_clean_no_action(self, mock_broker, base_config):
        mock_broker.get_positions = AsyncMock(return_value=[])
        r = PositionReconciler(mock_broker, base_config)
        calls = []
        async def cb(s, q): calls.append(s)
        r.set_signal_callback(cb)
        await r._reconcile_once()
        assert not calls

    @pytest.mark.asyncio
    async def test_phantom_triggers_callback(self, mock_broker, base_config):
        mock_broker.get_positions = AsyncMock(return_value=[
            {"tradingsymbol": "NIFTY25JAN22000CE", "quantity": 50}])
        r = PositionReconciler(mock_broker, base_config)
        calls = []
        async def cb(s, q): calls.append(s)
        r.set_signal_callback(cb)
        await r._reconcile_once()
        assert calls and calls[0] == "NIFTY25JAN22000CE"

    @pytest.mark.asyncio
    async def test_orphan_cleared(self, mock_broker, base_config):
        mock_broker.get_positions = AsyncMock(return_value=[])
        r = PositionReconciler(mock_broker, base_config)
        r.register_position(KnownPosition(
            symbol="SYM", quantity=50, entry_price=100.0,
            entry_time=datetime.now(tz=timezone.utc), option_type="CE", order_id="X"))
        await r._reconcile_once()
        assert "SYM" not in r.get_known_positions()

    @pytest.mark.asyncio
    async def test_qty_delta_corrected(self, mock_broker, base_config):
        mock_broker.get_positions = AsyncMock(return_value=[
            {"tradingsymbol": "SYM", "quantity": 25}])
        r = PositionReconciler(mock_broker, base_config)
        r.register_position(KnownPosition(
            symbol="SYM", quantity=50, entry_price=100.0,
            entry_time=datetime.now(tz=timezone.utc), option_type="CE", order_id="X"))
        await r._reconcile_once()
        assert r.get_known_positions()["SYM"].quantity == 25


# ── OHLC Aggregator ───────────────────────────────────────────────────

class TestOHLCAggregator:
    @pytest.mark.asyncio
    async def test_minute_rollover(self, tmp_path):
        agg = OHLCAggregator(data_dir=str(tmp_path))
        done = []
        async def cap(c): done.append(c)
        agg.subscribe(cap)
        base = datetime(2025,1,15,9,15,tzinfo=timezone.utc).timestamp()
        await agg.ingest_tick(Tick("N",22000.0,100,base+10))
        await agg.ingest_tick(Tick("N",22010.0,200,base+30))
        await agg.ingest_tick(Tick("N",22050.0,100,base+70))
        assert len(done)==1 and done[0].volume==300

    @pytest.mark.asyncio
    async def test_force_close(self, tmp_path):
        agg = OHLCAggregator(data_dir=str(tmp_path))
        done = []
        async def cap(c): done.append(c)
        agg.subscribe(cap)
        await agg.ingest_tick(Tick("N",22000.0,100,time.time()))
        await agg.force_close_all()
        assert len(done)==1 and done[0].is_complete


# ── Strategy ─────────────────────────────────────────────────────────

class TestBreakoutStrategy:
    def test_daily_reset(self, base_config):
        s = BreakoutStrategy(base_config)
        s._ce_signal_fired = True; s._in_position = True
        s._reset_daily_state()
        assert not s._ce_signal_fired and not s._in_position

    def test_ema_constant(self, base_config):
        s = BreakoutStrategy(base_config)
        assert abs(s._ema(np.array([100.0]*30), 9) - 100.0) < 0.01

    def test_ema_rising_above_midpoint(self, base_config):
        s = BreakoutStrategy(base_config)
        assert s._ema(np.linspace(100.0,200.0,30), 9) > 150.0

    @pytest.mark.asyncio
    async def test_no_signal_during_range(self, base_config):
        s = BreakoutStrategy(base_config)
        sigs = []
        s.subscribe(lambda x: sigs.append(x))
        base = datetime(2025,1,15,3,45,tzinfo=timezone.utc)
        for i in range(10):
            await s.on_candle(make_candle(base+timedelta(minutes=i), 22000.0))
        assert not sigs


# ── Options Selector ──────────────────────────────────────────────────

class TestOptionsSelector:
    @pytest.mark.asyncio
    async def test_atm_nifty(self, mock_broker, base_config):
        assert await OptionsSelector(mock_broker, base_config).get_atm_strike("NIFTY", 22134.75) == 22150

    @pytest.mark.asyncio
    async def test_atm_banknifty(self, mock_broker, base_config):
        assert await OptionsSelector(mock_broker, base_config).get_atm_strike("BANKNIFTY", 48450.0) == 48500


# ── Scheduler ─────────────────────────────────────────────────────────

class TestScheduler:
    def test_weekday_trading(self):
        import pytz
        mon = pytz.timezone("Asia/Kolkata").localize(datetime(2025,1,13,10,0))
        assert is_trading_day(mon)

    def test_saturday_not_trading(self):
        import pytz
        sat = pytz.timezone("Asia/Kolkata").localize(datetime(2025,1,11,10,0))
        assert not is_trading_day(sat)


# ── Integration ───────────────────────────────────────────────────────

class TestIntegration:
    @pytest.mark.asyncio
    async def test_full_pipeline_with_validation(self, tmp_path, base_config):
        from core.data_validator import ValidationStats
        stats = ValidationStats()
        agg = OHLCAggregator(data_dir=str(tmp_path))
        strategy = BreakoutStrategy(base_config)
        received = []

        async def on_candle(c):
            if stats.check_candle(c):
                received.append(c)
                await strategy.on_candle(c)

        agg.subscribe(on_candle)
        base = datetime(2025,1,15,9,15,tzinfo=timezone.utc).timestamp()
        for i in range(5): await agg.ingest_tick(Tick("N",22000.0+i,100,base+i*10))
        for i in range(5): await agg.ingest_tick(Tick("N",22050.0+i,150,base+60+i*10))

        assert len(received)==1
        assert stats.candles_accepted==1 and stats.candles_rejected==0
