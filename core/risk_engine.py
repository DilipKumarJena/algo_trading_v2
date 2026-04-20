"""
Risk Engine
===========
Centralised, always-on risk enforcement layer.

Responsibilities
----------------
1. Daily loss limit (hard stop when PnL hits max_daily_loss)
2. Per-trade loss limit (stop-loss as % of premium paid)
3. Maximum drawdown from peak equity
4. Kill switch (manual or automatic)
5. Position exposure guard (max capital at risk at any time)
6. Trade count throttle (per day)
7. Consecutive-loss circuit breaker (pause after N losses in a row)

All checks are O(1). The engine is stateless across restarts
by design; state is intentionally reset each day.

Usage
-----
    engine = RiskEngine(config)

    # Before placing an order
    ok, reason = engine.pre_trade_check(
        current_open_positions=1,
        estimated_premium=120.0,
        quantity=50,
    )
    if not ok:
        logger.warning(f"Trade blocked: {reason}")
        return

    # After a trade fills
    engine.record_fill(premium_paid=120.0)

    # After a position closes
    engine.record_close(entry_premium=120.0, exit_premium=85.0)

    # Manual kill switch
    engine.activate_kill_switch("manual override")
"""

import datetime
from dataclasses import dataclass, field
from typing import Optional, Tuple

from core.logger import get_logger

logger = get_logger("risk_engine")


@dataclass
class RiskState:
    """Mutable risk state. One instance per trading session."""
    date: datetime.date = field(default_factory=datetime.date.today)
    realized_pnl: float = 0.0          # Closed P&L today (INR)
    unrealized_pnl: float = 0.0        # Open P&L estimate (INR)
    capital_at_risk: float = 0.0       # Total premium in open positions
    peak_equity: float = 0.0           # Highest intraday equity
    trade_count: int = 0               # Trades placed today
    win_count: int = 0
    loss_count: int = 0
    consecutive_losses: int = 0
    kill_switch_active: bool = False
    kill_switch_reason: str = ""


class RiskEngine:
    """
    Single source of truth for all risk decisions.
    Thread-safe via single-threaded asyncio design.
    """

    def __init__(self, config: dict):
        risk_cfg = config.get("risk", {})

        # --- Limits (loaded from config) ---
        self.max_daily_loss: float   = float(risk_cfg.get("max_daily_loss", 10000))
        self.max_daily_trades: int   = int(risk_cfg.get("max_daily_trades", 6))
        self.max_open_positions: int = int(risk_cfg.get("max_open_positions", 2))
        self.max_capital_at_risk: float = float(risk_cfg.get("max_capital_at_risk", 50000))
        self.max_loss_per_trade_pct: float = float(risk_cfg.get("max_loss_per_trade_pct", 50.0))
        self.max_drawdown: float     = float(risk_cfg.get("max_drawdown", 15000))
        self.consecutive_loss_limit: int = int(risk_cfg.get("consecutive_loss_limit", 3))

        self._state = RiskState()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _reset_if_new_day(self):
        today = datetime.date.today()
        if self._state.date != today:
            old = self._state
            self._state = RiskState(date=today)
            logger.info(
                f"RiskEngine: daily reset. "
                f"Yesterday PnL={old.realized_pnl:+.0f} "
                f"Trades={old.trade_count} "
                f"W/L={old.win_count}/{old.loss_count}"
            )

    @property
    def state(self) -> RiskState:
        self._reset_if_new_day()
        return self._state

    # ------------------------------------------------------------------
    # Primary gate: call before every order
    # ------------------------------------------------------------------

    def pre_trade_check(
        self,
        current_open_positions: int,
        estimated_premium: float,
        quantity: int,
    ) -> Tuple[bool, str]:
        """
        Returns (allowed: bool, reason: str).
        reason is empty string when allowed.
        """
        s = self.state  # triggers daily reset if needed

        if s.kill_switch_active:
            return False, f"Kill switch active: {s.kill_switch_reason}"

        if s.realized_pnl <= -self.max_daily_loss:
            self.activate_kill_switch(
                f"Daily loss limit hit: {s.realized_pnl:+.0f} <= -{self.max_daily_loss}"
            )
            return False, f"Max daily loss (₹{self.max_daily_loss:,.0f}) reached."

        drawdown = s.peak_equity - (s.realized_pnl + s.unrealized_pnl)
        if drawdown >= self.max_drawdown:
            self.activate_kill_switch(f"Max drawdown hit: {drawdown:.0f}")
            return False, f"Max drawdown (₹{self.max_drawdown:,.0f}) reached."

        if s.trade_count >= self.max_daily_trades:
            return False, f"Daily trade limit ({self.max_daily_trades}) reached."

        if current_open_positions >= self.max_open_positions:
            return False, f"Max open positions ({self.max_open_positions}) reached."

        order_risk = estimated_premium * quantity
        if s.capital_at_risk + order_risk > self.max_capital_at_risk:
            return False, (
                f"Capital-at-risk limit: "
                f"existing ₹{s.capital_at_risk:,.0f} + "
                f"new ₹{order_risk:,.0f} > max ₹{self.max_capital_at_risk:,.0f}"
            )

        if s.consecutive_losses >= self.consecutive_loss_limit:
            return False, (
                f"Consecutive loss circuit breaker: "
                f"{s.consecutive_losses} losses in a row "
                f"(limit={self.consecutive_loss_limit})"
            )

        return True, ""

    # ------------------------------------------------------------------
    # State updates: call after fills / closes
    # ------------------------------------------------------------------

    def record_fill(self, premium_paid: float, quantity: int = 1):
        """Call when a BUY order is confirmed filled."""
        s = self.state
        s.trade_count += 1
        s.capital_at_risk += premium_paid * quantity
        logger.info(
            f"RiskEngine: fill recorded. "
            f"capital_at_risk=₹{s.capital_at_risk:,.0f} "
            f"trades_today={s.trade_count}"
        )

    def record_close(
        self,
        entry_premium: float,
        exit_premium: float,
        quantity: int = 1,
    ):
        """Call when a position is fully closed."""
        s = self.state
        pnl = (exit_premium - entry_premium) * quantity
        s.realized_pnl += pnl
        s.capital_at_risk = max(0.0, s.capital_at_risk - entry_premium * quantity)
        s.unrealized_pnl = 0.0  # simplification; update per tick for accuracy

        if pnl > 0:
            s.win_count += 1
            s.consecutive_losses = 0
        else:
            s.loss_count += 1
            s.consecutive_losses += 1

        # Update peak equity
        total_equity = s.realized_pnl + s.unrealized_pnl
        if total_equity > s.peak_equity:
            s.peak_equity = total_equity

        logger.info(
            f"RiskEngine: close recorded. "
            f"pnl=₹{pnl:+,.0f} "
            f"daily_pnl=₹{s.realized_pnl:+,.0f} "
            f"consecutive_losses={s.consecutive_losses}"
        )

        # Automatic kill switch on daily loss limit
        if s.realized_pnl <= -self.max_daily_loss:
            self.activate_kill_switch(
                f"Daily loss limit hit after close: {s.realized_pnl:+.0f}"
            )

    def update_unrealized_pnl(self, pnl: float):
        """Update mark-to-market P&L for open positions (call on each tick)."""
        s = self.state
        s.unrealized_pnl = pnl
        total = s.realized_pnl + pnl
        if total > s.peak_equity:
            s.peak_equity = total

    # ------------------------------------------------------------------
    # Kill switch
    # ------------------------------------------------------------------

    def activate_kill_switch(self, reason: str = "manual"):
        s = self.state
        if not s.kill_switch_active:
            s.kill_switch_active = True
            s.kill_switch_reason = reason
            logger.critical(f"🚨 KILL SWITCH ACTIVATED: {reason}")

    def deactivate_kill_switch(self):
        """Manual reset - use with extreme caution."""
        s = self.state
        s.kill_switch_active = False
        s.kill_switch_reason = ""
        logger.warning("Kill switch DEACTIVATED manually.")

    @property
    def is_halted(self) -> bool:
        return self.state.kill_switch_active

    # ------------------------------------------------------------------
    # Per-trade stop loss helper
    # ------------------------------------------------------------------

    def should_stop_loss(self, entry_premium: float, current_premium: float) -> bool:
        """Returns True if current option price has fallen past stop-loss threshold."""
        if entry_premium <= 0:
            return False
        loss_pct = ((entry_premium - current_premium) / entry_premium) * 100.0
        if loss_pct >= self.max_loss_per_trade_pct:
            logger.warning(
                f"Stop-loss triggered: entry={entry_premium:.1f} "
                f"current={current_premium:.1f} "
                f"loss={loss_pct:.1f}% >= {self.max_loss_per_trade_pct}%"
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        s = self.state
        return {
            "date": str(s.date),
            "realized_pnl": round(s.realized_pnl, 2),
            "unrealized_pnl": round(s.unrealized_pnl, 2),
            "capital_at_risk": round(s.capital_at_risk, 2),
            "trade_count": s.trade_count,
            "win_count": s.win_count,
            "loss_count": s.loss_count,
            "consecutive_losses": s.consecutive_losses,
            "kill_switch_active": s.kill_switch_active,
            "kill_switch_reason": s.kill_switch_reason,
        }
