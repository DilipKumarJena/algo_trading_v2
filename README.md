# AlgoTrader India v2 — Production-Grade NSE/BSE Options Trading System

> **"Perfect" = failure-resistant, capital-protecting, and observable.**

---

## What's New in v2

| Module | v1 | v2 |
|---|---|---|
| `core/risk_engine.py` | ❌ (scattered) | ✅ Centralised — daily loss, drawdown, kill switch, consecutive-loss breaker |
| `core/data_validator.py` | ❌ | ✅ Every candle + tick validated before strategy sees it |
| `core/reconciler.py` | ❌ | ✅ Background broker truth-sync — detects phantom, orphan, qty-delta positions |
| `core/performance.py` | ❌ | ✅ Sharpe, Sortino, drawdown, profit factor, expectancy — real-time |
| `core/regime_detector.py` | ❌ | ✅ TRENDING / SIDEWAYS / VOLATILE — EMA spread + ATR percentile |
| `core/position_sizer.py` | ❌ (fixed qty) | ✅ Fractional Kelly + volatility scaling + portfolio heat guard |
| `core/websocket_handler.py` | Tick → aggregator | Tick → **validator** → aggregator |
| `core/order_engine.py` | RiskGuard only | Risk engine + position sizer + **stop-loss monitor loop** + perf tracking |
| `core/orchestrator.py` | 5-module wire | **Full 10-module pipeline** with regime-aware routing |
| `dashboard/app.py` | ❌ | ✅ Streamlit live dashboard — equity curve, P&L, positions, regime |
| `tests/test_suite.py` | ~25 tests | **50+ tests** covering all v2 modules |

---

## System Architecture

```
WebSocket feed
     │
     ▼
Tick Validator ─── rejects stale / malformed ticks
     │
     ▼
OHLC Aggregator ── O(1) memory, streams to disk
     │
     ▼
Candle Validator ── rejects bad candles before strategy
     │
     ▼
Regime Detector ── TRENDING / SIDEWAYS / VOLATILE
     │
     ▼
Breakout Strategy ── EMA9/EMA21 trend filter + ORB
     │ signal
     ▼
Risk Engine ─────── daily loss / drawdown / kill switch
     │ allowed
     ▼
Position Sizer ──── Kelly × volatility × portfolio heat
     │ lots
     ▼
Order Engine ─────── idempotency + retry + stop-loss monitor
     │
     ▼
Broker API (Zerodha / AngelOne / Fyers / Upstox)
     │
     ▼
Reconciler (background) ── phantom / orphan / qty-delta detection
     │
     ▼
Performance Analytics ── real-time Sharpe, drawdown, win rate
     │
     ▼
Dashboard (Streamlit) ── live equity, metrics, log tail
```

---

## Quick Start

### 1. Install dependencies

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp config/config.json config/config.local.json
# Fill in your broker credentials
cp config/.env.example config/.env
# Set ALGO_ZERODHA_API_KEY etc.
```

### 3. Paper trade (no real orders)

```bash
python main.py --broker zerodha --instrument NIFTY --mode paper
```

### 4. Live trade

```bash
python main.py --broker zerodha --instrument NIFTY --mode live
```

### 5. Run dashboard

```bash
streamlit run dashboard/app.py
```

### 6. Run tests

```bash
pytest tests/ -v --tb=short
```

---

## Risk Engine — Configuration Reference

```json
"risk": {
  "max_daily_loss": 10000,          // Hard stop (INR). Kill switch fires at this loss.
  "max_daily_trades": 6,            // Max orders per day (entries + exits).
  "max_open_positions": 2,          // Max simultaneous open positions.
  "max_capital_at_risk": 50000,     // Total premium in open positions at any time.
  "max_loss_per_trade_pct": 50.0,   // Stop-loss: exit if option falls 50% from entry.
  "max_drawdown": 15000,            // Kill switch fires if peak-to-trough exceeds this.
  "consecutive_loss_limit": 3,      // Circuit breaker: pause after 3 losses in a row.
  "min_option_ltp": 10.0            // Reject illiquid contracts below this LTP.
}
```

## Position Sizer — Configuration Reference

```json
"sizing": {
  "total_capital": 500000,          // Total allocated capital (INR).
  "kelly_divisor": 2.0,             // 2.0 = Half-Kelly (recommended). 1.0 = Full Kelly.
  "max_single_trade_pct": 0.04,     // Max 4% of capital per trade.
  "max_portfolio_heat_pct": 0.10,   // Max 10% of capital in open positions simultaneously.
  "reference_atr": 50.0,            // Typical ATR for your instrument.
  "max_lots": 10,                   // Hard cap on lots per order.
  "default_win_rate": 0.50,         // Used for Kelly until backtest data available.
  "default_reward_risk": 1.5        // Avg win / avg loss ratio.
}
```

---

## File Structure

```
algo_trading/
├── main.py                      # Entry point
├── config/
│   ├── config.json              # Full configuration (with v2 sections)
│   └── .env.example
├── core/
│   ├── broker_base.py           # Abstract broker interface + registry
│   ├── config_loader.py         # JSON + .env loader
│   ├── data_validator.py        # ★ NEW: Candle + tick integrity checks
│   ├── historical_loader.py     # Parquet cache + lazy month chunks
│   ├── logger.py                # Structured JSON logging (3 streams)
│   ├── ohlc_aggregator.py       # Tick → 1-min OHLC, O(1) memory
│   ├── options_selector.py      # ATM, expiry, broker symbol formatting
│   ├── orchestrator.py          # ★ UPGRADED: 10-module pipeline
│   ├── order_engine.py          # ★ UPGRADED: risk + sizer + SL monitor
│   ├── performance.py           # ★ NEW: Sharpe, drawdown, win rate
│   ├── position_sizer.py        # ★ NEW: Fractional Kelly + vol scaling
│   ├── reconciler.py            # ★ NEW: Broker truth sync
│   ├── regime_detector.py       # ★ NEW: TRENDING/SIDEWAYS/VOLATILE
│   ├── risk_engine.py           # ★ NEW: Central risk enforcement
│   ├── scheduler.py             # IST-aware 09:00–15:30 schedule
│   └── websocket_handler.py     # ★ UPGRADED: with tick validator
├── brokers/
│   ├── zerodha.py               # Kite Connect v3
│   ├── angelone.py              # SmartAPI + TOTP
│   ├── fyers.py                 # Fyers API v3
│   └── upstox.py                # Upstox v2 + protobuf
├── strategies/
│   └── breakout_strategy.py     # ORB + EMA9/21 trend filter
├── dashboard/
│   └── app.py                   # ★ NEW: Streamlit live dashboard
├── tests/
│   └── test_suite.py            # ★ UPGRADED: 50+ tests
├── utils/
│   └── refresh_token.py         # Daily token refresh
├── deploy/
│   ├── setup_vps.sh             # Ubuntu VPS setup
│   └── algotrader.service       # Hardened systemd unit
└── requirements.txt             # ★ UPGRADED: includes streamlit
```

---

## Deployment (VPS)

```bash
sudo bash deploy/setup_vps.sh
sudo systemctl start algotrader
sudo journalctl -u algotrader -f
```

Dashboard (expose via nginx/reverse proxy on port 8501):

```bash
streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

---

## Hard Truths

This system is now:
- ✅ **Stable** — reconnects, validates, reconciles
- ✅ **Safe** — daily loss, drawdown, stop-loss, kill switch
- ✅ **Observable** — structured logs, live dashboard, performance analytics
- ✅ **Deployable** — systemd, logrotate, cron token refresh

But:
- ❌ **Not guaranteed profitable** — edge ≠ infrastructure
- ❌ **Strategy needs your own backtest + forward test** before live capital
- ❌ **Option pricing data** for realistic backtesting requires TrueData or similar

### Recommended path before going live

1. Run `python main.py --mode paper` for 2–4 weeks
2. Check `logs/analytics.jsonl` — Sharpe > 1.5, max drawdown < 10%?
3. Trade with ₹50,000 for 2 weeks (minimum viable live test)
4. Scale capital only after consistent forward-test results
