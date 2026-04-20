"""
AlgoTrader India – Live Dashboard
===================================
Run: streamlit run dashboard/app.py

Displays:
- Live risk engine state (kill switch, daily PnL, drawdown)
- Open positions with current premium and unrealised P&L
- Closed trade history with performance metrics
- Regime indicator
- Candle data (today)
- Reconciler status

Data sources: reads from log files and data directory.
Refreshes every 5 seconds.
"""

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# ---------- Config ----------
ANALYTICS_LOG = Path("logs/analytics.jsonl")
ORDERS_LOG    = Path("logs/orders.jsonl")
SIGNALS_LOG   = Path("logs/signals.log")
SYSTEM_LOG    = Path("logs/system.log")
TRADE_LOG     = Path("logs/trades.log")
CANDLE_DIR    = Path("data/candles")
REFRESH_SEC   = 5

st.set_page_config(
    page_title="AlgoTrader India Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS overrides
st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .metric-card { background: #1e1e2e; border-radius: 8px; padding: 12px 16px; }
    .red-text { color: #f38ba8; font-weight: bold; }
    .green-text { color: #a6e3a1; font-weight: bold; }
    .yellow-text { color: #f9e2af; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ---------- Data loaders ----------

@st.cache_data(ttl=REFRESH_SEC)
def load_analytics() -> pd.DataFrame:
    if not ANALYTICS_LOG.exists():
        return pd.DataFrame()
    rows = []
    with open(ANALYTICS_LOG) as f:
        for line in f:
            try:
                rows.append(json.loads(line.strip()))
            except Exception:
                pass
    return pd.DataFrame(rows) if rows else pd.DataFrame()


@st.cache_data(ttl=REFRESH_SEC)
def load_orders() -> pd.DataFrame:
    if not ORDERS_LOG.exists():
        return pd.DataFrame()
    rows = []
    seen = {}
    with open(ORDERS_LOG) as f:
        for line in f:
            try:
                d = json.loads(line.strip())
                seen[d.get("order_id", "?")] = d
            except Exception:
                pass
    return pd.DataFrame(list(seen.values())) if seen else pd.DataFrame()


@st.cache_data(ttl=REFRESH_SEC)
def load_recent_log_lines(path: Path, n: int = 50) -> list:
    if not path.exists():
        return []
    lines = []
    with open(path) as f:
        for line in f:
            lines.append(line.strip())
    return lines[-n:]


@st.cache_data(ttl=REFRESH_SEC)
def load_candles_today() -> pd.DataFrame:
    today = pd.Timestamp.utcnow().strftime("%Y%m%d")
    files = list(CANDLE_DIR.glob(f"*{today}*.csv"))
    if not files:
        files = list(CANDLE_DIR.glob(f"*{today}*.parquet"))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        if f.suffix == ".csv":
            dfs.append(pd.read_csv(f))
        else:
            dfs.append(pd.read_parquet(f))
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.sort_values("timestamp", inplace=True)
    return df


# ---------- Metrics helpers ----------

def pnl_color(val: float) -> str:
    if val > 0:
        return "normal"
    if val < 0:
        return "inverse"
    return "off"


def compute_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float((peak - equity).max())


# ---------- Layout ----------

st.title("📈 AlgoTrader India — Live Dashboard")

# Auto-refresh using meta refresh
st.markdown(
    f"<meta http-equiv='refresh' content='{REFRESH_SEC}'>",
    unsafe_allow_html=True,
)
st.caption(f"Auto-refreshes every {REFRESH_SEC}s | Last update: {pd.Timestamp.now().strftime('%H:%M:%S')}")

trades_df  = load_analytics()
orders_df  = load_orders()
candles_df = load_candles_today()

# ── Row 1: Key metrics ─────────────────────────────────────────────────
col1, col2, col3, col4, col5, col6 = st.columns(6)

if not trades_df.empty and "net_pnl" in trades_df.columns:
    total_pnl   = trades_df["net_pnl"].sum()
    trade_count = len(trades_df)
    wins        = (trades_df["net_pnl"] > 0).sum()
    win_rate    = wins / trade_count * 100 if trade_count else 0
    equity      = trades_df["net_pnl"].cumsum()
    max_dd      = compute_drawdown(equity)
    avg_trade   = trades_df["net_pnl"].mean()
else:
    total_pnl = trade_count = win_rate = max_dd = avg_trade = 0
    equity = pd.Series([0.0])

col1.metric("Total P&L (₹)", f"₹{total_pnl:+,.0f}", delta_color=pnl_color(total_pnl))
col2.metric("Trades Today",   str(trade_count))
col3.metric("Win Rate",       f"{win_rate:.0f}%")
col4.metric("Avg Trade (₹)",  f"₹{avg_trade:+,.0f}", delta_color=pnl_color(avg_trade))
col5.metric("Max Drawdown",   f"₹{max_dd:,.0f}", delta_color="inverse" if max_dd > 0 else "off")

# Kill switch indicator
kill_active = False
recent_system = load_recent_log_lines(SYSTEM_LOG, 200)
for line in reversed(recent_system):
    if "KILL SWITCH ACTIVATED" in line:
        kill_active = True
        break
    if "Kill switch DEACTIVATED" in line:
        kill_active = False
        break
col6.metric(
    "Kill Switch",
    "🔴 ACTIVE" if kill_active else "🟢 OFF",
    delta_color="inverse" if kill_active else "normal",
)

st.divider()

# ── Row 2: Equity curve + candle chart ────────────────────────────────
left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("📊 Equity Curve")
    if not trades_df.empty and "net_pnl" in trades_df.columns:
        curve = trades_df["net_pnl"].cumsum().reset_index(drop=True)
        curve.name = "Net P&L (₹)"
        st.line_chart(curve)
    else:
        st.info("No closed trades yet.")

with right_col:
    st.subheader("🕯 Today's Index Candles (1-min)")
    if not candles_df.empty and "close" in candles_df.columns:
        st.line_chart(candles_df.set_index("timestamp")["close"])
    else:
        st.info("No candle data for today.")

st.divider()

# ── Row 3: Orders + Signals ───────────────────────────────────────────
left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("📋 Recent Orders")
    if not orders_df.empty:
        display_cols = [c for c in ["submitted_at", "symbol", "transaction_type",
                                    "quantity", "state", "avg_price", "order_id"]
                        if c in orders_df.columns]
        st.dataframe(
            orders_df[display_cols].tail(20).sort_values(
                "submitted_at" if "submitted_at" in display_cols else display_cols[0],
                ascending=False
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No orders yet.")

with right_col:
    st.subheader("📶 Recent Signals")
    signal_lines = load_recent_log_lines(TRADE_LOG, 30)
    if signal_lines:
        for line in reversed(signal_lines[-15:]):
            try:
                d = json.loads(line)
                st.text(f"{d.get('event','?'):20s}  {d.get('symbol',''):<30s}  {d.get('ltp','')}")
            except Exception:
                st.text(line[:120])
    else:
        st.info("No signals yet.")

st.divider()

# ── Row 4: Trade history table + performance stats ────────────────────
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("📜 Closed Trades")
    if not trades_df.empty:
        show_cols = [c for c in ["exit_time", "symbol", "direction", "entry_price",
                                  "exit_price", "quantity", "gross_pnl", "net_pnl"]
                     if c in trades_df.columns]
        styled = trades_df[show_cols].copy()
        if "net_pnl" in styled.columns:
            def color_pnl(val):
                color = "#a6e3a1" if val > 0 else "#f38ba8" if val < 0 else "white"
                return f"color: {color}"
            st.dataframe(
                styled.tail(30).sort_values("exit_time" if "exit_time" in styled.columns else show_cols[0], ascending=False),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.dataframe(styled.tail(30), use_container_width=True, hide_index=True)
    else:
        st.info("No trade history yet.")

with right_col:
    st.subheader("📐 Performance Stats")
    if not trades_df.empty and "net_pnl" in trades_df.columns:
        pnl_arr = trades_df["net_pnl"]
        wins_df = pnl_arr[pnl_arr > 0]
        losses_df = pnl_arr[pnl_arr < 0]
        gross_wins = wins_df.sum()
        gross_losses = abs(losses_df.sum())
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")

        import numpy as np
        std = pnl_arr.std()
        sharpe = (pnl_arr.mean() / std * (252 ** 0.5)) if std > 0 else 0

        st.metric("Profit Factor", f"{profit_factor:.2f}")
        st.metric("Sharpe (approx)", f"{sharpe:.2f}")
        st.metric("Avg Win",  f"₹{wins_df.mean():,.0f}" if len(wins_df) > 0 else "N/A")
        st.metric("Avg Loss", f"₹{losses_df.mean():,.0f}" if len(losses_df) > 0 else "N/A")
        st.metric("Best Trade",  f"₹{pnl_arr.max():+,.0f}")
        st.metric("Worst Trade", f"₹{pnl_arr.min():+,.0f}")
    else:
        st.info("Awaiting first trade.")

st.divider()

# ── Row 5: System log tail ─────────────────────────────────────────────
with st.expander("🔧 System Log (last 30 lines)", expanded=False):
    sys_lines = load_recent_log_lines(SYSTEM_LOG, 30)
    if sys_lines:
        for line in reversed(sys_lines):
            try:
                d = json.loads(line)
                level = d.get("level", "INFO")
                msg   = d.get("msg", line)
                ts    = d.get("ts", "")[:19]
                color = {"ERROR": "🔴", "WARNING": "🟡", "CRITICAL": "🚨"}.get(level, "⚪")
                st.text(f"{color} {ts}  [{level:8s}] {msg[:120]}")
            except Exception:
                st.text(line[:120])
    else:
        st.info("No system log yet.")
