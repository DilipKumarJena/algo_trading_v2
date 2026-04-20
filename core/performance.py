"""
Performance Analytics Engine
=============================
Tracks and computes trade-level and portfolio-level statistics in real time.

Metrics
-------
- Total P&L (realised)
- Win rate, average win, average loss, profit factor
- Sharpe ratio (annualised, using daily returns)
- Sortino ratio
- Maximum drawdown (₹ and %)
- Average holding time
- Consecutive wins / losses
- Trades per day
- CAGR (if multi-day data available)

All calculations are incremental where possible (O(1) update).

Usage
-----
    analytics = PerformanceAnalytics()

    # After each trade closes
    analytics.record_trade(
        symbol="NFO:NIFTY25JAN22150CE",
        entry_price=120.0,
        exit_price=85.0,
        quantity=50,
        entry_time=datetime(...),
        exit_time=datetime(...),
        direction="CE",
    )

    # Get current stats
    stats = analytics.summary()
    print(stats["sharpe_ratio"], stats["max_drawdown"])

    # Persist to file (JSONL)
    analytics.flush_to_file("logs/analytics.jsonl")
"""

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np

from core.logger import get_logger

logger = get_logger("performance")

ANALYTICS_LOG = Path("logs/analytics.jsonl")


@dataclass
class ClosedTrade:
    symbol: str
    direction: str          # "CE" | "PE"
    entry_price: float
    exit_price: float
    quantity: int
    entry_time: datetime
    exit_time: datetime
    gross_pnl: float        # (exit - entry) × qty
    net_pnl: float          # gross - commissions (estimate)
    holding_seconds: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["entry_time"] = self.entry_time.isoformat()
        d["exit_time"] = self.exit_time.isoformat()
        return d


class PerformanceAnalytics:
    """
    Incremental trade performance tracker.
    """

    # Rough brokerage estimate (per order, one side)
    BROKERAGE_PER_ORDER = 20.0   # ₹20 flat per order (Zerodha/Upstox)
    # NSE options transaction cost (approx)
    TRANSACTION_COST_PCT = 0.0003   # 0.03% of premium × qty

    def __init__(self):
        self._trades: List[ClosedTrade] = []
        self._equity_curve: List[float] = [0.0]  # cumulative net PnL after each trade
        self._daily_returns: List[float] = []
        self._current_day: Optional[str] = None
        self._day_start_equity: float = 0.0

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_trade(
        self,
        symbol: str,
        entry_price: float,
        exit_price: float,
        quantity: int,
        entry_time: datetime,
        exit_time: datetime,
        direction: str = "CE",
    ):
        gross = (exit_price - entry_price) * quantity
        # Estimate transaction costs: two orders (entry + exit)
        cost = (
            self.BROKERAGE_PER_ORDER * 2
            + entry_price * quantity * self.TRANSACTION_COST_PCT
            + exit_price * quantity * self.TRANSACTION_COST_PCT
        )
        net = gross - cost
        holding = max(0, int((exit_time - entry_time).total_seconds()))

        trade = ClosedTrade(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            entry_time=entry_time,
            exit_time=exit_time,
            gross_pnl=gross,
            net_pnl=net,
            holding_seconds=holding,
        )
        self._trades.append(trade)

        # Update equity curve
        last_equity = self._equity_curve[-1]
        new_equity = last_equity + net
        self._equity_curve.append(new_equity)

        # Track daily returns
        trade_date = exit_time.strftime("%Y-%m-%d")
        if trade_date != self._current_day:
            if self._current_day is not None:
                daily_return = new_equity - self._day_start_equity
                self._daily_returns.append(daily_return)
            self._current_day = trade_date
            self._day_start_equity = last_equity

        self._append_to_log(trade)

        logger.info(
            f"Trade recorded: {symbol} "
            f"entry={entry_price:.1f} exit={exit_price:.1f} "
            f"qty={quantity} net_pnl=₹{net:+,.0f}"
        )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def total_trades(self) -> int:
        return len(self._trades)

    def total_pnl(self) -> float:
        return self._equity_curve[-1] if self._equity_curve else 0.0

    def win_rate(self) -> float:
        if not self._trades:
            return 0.0
        wins = sum(1 for t in self._trades if t.net_pnl > 0)
        return wins / len(self._trades)

    def profit_factor(self) -> float:
        gross_wins = sum(t.net_pnl for t in self._trades if t.net_pnl > 0)
        gross_losses = abs(sum(t.net_pnl for t in self._trades if t.net_pnl < 0))
        return gross_wins / gross_losses if gross_losses > 0 else float("inf")

    def average_win(self) -> float:
        wins = [t.net_pnl for t in self._trades if t.net_pnl > 0]
        return sum(wins) / len(wins) if wins else 0.0

    def average_loss(self) -> float:
        losses = [t.net_pnl for t in self._trades if t.net_pnl < 0]
        return sum(losses) / len(losses) if losses else 0.0

    def expectancy(self) -> float:
        """Expected PnL per trade."""
        if not self._trades:
            return 0.0
        wr = self.win_rate()
        return wr * self.average_win() + (1 - wr) * self.average_loss()

    def max_drawdown(self) -> float:
        """Maximum peak-to-trough drawdown in ₹."""
        eq = self._equity_curve
        if len(eq) < 2:
            return 0.0
        peak = eq[0]
        max_dd = 0.0
        for val in eq:
            if val > peak:
                peak = val
            dd = peak - val
            if dd > max_dd:
                max_dd = dd
        return max_dd

    def max_drawdown_pct(self) -> float:
        """Maximum drawdown as % of peak equity."""
        eq = self._equity_curve
        if len(eq) < 2:
            return 0.0
        peak = eq[0] if eq[0] != 0 else 0.01
        max_dd_pct = 0.0
        for val in eq:
            if val > peak:
                peak = val
            if peak != 0:
                dd_pct = (peak - val) / abs(peak) * 100
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct
        return max_dd_pct

    def sharpe_ratio(self, risk_free_rate_annual: float = 0.07) -> float:
        """
        Annualised Sharpe ratio using daily P&L returns.
        risk_free_rate_annual: annual risk-free rate (default 7% for India).
        """
        returns = self._daily_returns
        if len(returns) < 2:
            return 0.0
        arr = np.array(returns)
        daily_rf = risk_free_rate_annual / 252
        excess = arr - daily_rf
        std = np.std(excess, ddof=1)
        if std == 0:
            return 0.0
        return float(np.mean(excess) / std * math.sqrt(252))

    def sortino_ratio(self, risk_free_rate_annual: float = 0.07) -> float:
        """Sortino ratio (uses only downside deviation)."""
        returns = self._daily_returns
        if len(returns) < 2:
            return 0.0
        arr = np.array(returns)
        daily_rf = risk_free_rate_annual / 252
        excess = arr - daily_rf
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float("inf")
        downside_std = np.std(downside, ddof=1)
        if downside_std == 0:
            return 0.0
        return float(np.mean(excess) / downside_std * math.sqrt(252))

    def avg_holding_time_minutes(self) -> float:
        if not self._trades:
            return 0.0
        return sum(t.holding_seconds for t in self._trades) / len(self._trades) / 60.0

    def consecutive_wins(self) -> int:
        count = 0
        for t in reversed(self._trades):
            if t.net_pnl > 0:
                count += 1
            else:
                break
        return count

    def consecutive_losses(self) -> int:
        count = 0
        for t in reversed(self._trades):
            if t.net_pnl < 0:
                count += 1
            else:
                break
        return count

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        return {
            "total_trades": self.total_trades(),
            "total_pnl": round(self.total_pnl(), 2),
            "win_rate_pct": round(self.win_rate() * 100, 1),
            "profit_factor": round(self.profit_factor(), 2),
            "average_win": round(self.average_win(), 2),
            "average_loss": round(self.average_loss(), 2),
            "expectancy": round(self.expectancy(), 2),
            "max_drawdown": round(self.max_drawdown(), 2),
            "max_drawdown_pct": round(self.max_drawdown_pct(), 2),
            "sharpe_ratio": round(self.sharpe_ratio(), 3),
            "sortino_ratio": round(self.sortino_ratio(), 3),
            "avg_holding_time_min": round(self.avg_holding_time_minutes(), 1),
            "consecutive_wins": self.consecutive_wins(),
            "consecutive_losses": self.consecutive_losses(),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _append_to_log(self, trade: ClosedTrade):
        ANALYTICS_LOG.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(ANALYTICS_LOG, "a") as f:
                f.write(json.dumps(trade.to_dict()) + "\n")
        except Exception as e:
            logger.error(f"Failed to persist trade: {e}")

    def load_from_log(self, path: Optional[Path] = None) -> int:
        """Load historical trades from JSONL file. Returns count loaded."""
        path = path or ANALYTICS_LOG
        if not path.exists():
            return 0
        loaded = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    self.record_trade(
                        symbol=d["symbol"],
                        entry_price=d["entry_price"],
                        exit_price=d["exit_price"],
                        quantity=d["quantity"],
                        entry_time=datetime.fromisoformat(d["entry_time"]),
                        exit_time=datetime.fromisoformat(d["exit_time"]),
                        direction=d.get("direction", "CE"),
                    )
                    loaded += 1
                except Exception as e:
                    logger.warning(f"Skipping malformed trade log line: {e}")
        logger.info(f"Loaded {loaded} trades from {path}")
        return loaded
