"""
Portfolio simulator for the PULSELEAD strategy.
Strict no-lookahead: signals on day T execute at day T+1 open.
Metrics: CAGR, Sharpe, MaxDD, hit_rate, avg_win/avg_loss, turnover-adjusted return.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RISK_FREE_RATE = 0.04  # 4% annual proxy
# Simulated round-trip cost per PRD / BNB Hack scoring (cost_bps=140).
# 140 bps = 1.4% round-trip (maker+taker on both legs), matching competition scoring.
# The original 0.004 (40 bps) understated friction by 3.5x and made P&L appear too optimistic.
ROUND_TRIP_COST = 0.014  # 1.4% round-trip, corrected from prior 0.004


@dataclass
class Trade:
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    signal_date: pd.Timestamp
    allocation_pct: float
    max_hold_days: int = 5
    stop_loss_pct: float = 0.08
    profit_target_pct: float = 0.10
    social_exhaustion_threshold: float = 4.5
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_pct: Optional[float] = None

    @property
    def is_closed(self) -> bool:
        return self.exit_date is not None


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    cagr: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    hit_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    win_loss_ratio: float = 0.0
    total_trades: int = 0
    turnover_adj_return: float = 0.0
    annualized_return: float = 0.0

    def to_dict(self) -> dict:
        return {
            "cagr": round(self.cagr, 4),
            "sharpe": round(self.sharpe, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "hit_rate": round(self.hit_rate, 4),
            "avg_win": round(self.avg_win, 4),
            "avg_loss": round(self.avg_loss, 4),
            "win_loss_ratio": round(self.win_loss_ratio, 4),
            "total_trades": self.total_trades,
            "turnover_adj_return": round(self.turnover_adj_return, 4),
            "annualized_return": round(self.annualized_return, 4),
        }


def simulate_portfolio(
    merged_df: pd.DataFrame,
    lag_model: dict,
    params: dict,
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 100.0,
    fg_series: pd.Series | None = None,
) -> BacktestResult:
    """
    Simulate the PULSELEAD portfolio over [start_date, end_date].

    Rules:
      - Signal on day T -> enter at day T+1 open (no lookahead)
      - Exit on: profit target, stop loss, time stop, social exhaustion
      - Max concurrent positions = params["max_positions"]; <=2 new positions/day
      - No duplicate open position per token
    """
    from .emitter import StrategyParameters
    p = (
        StrategyParameters(**{k: v for k, v in params.items() if k in StrategyParameters.model_fields})
        if params
        else StrategyParameters()
    )

    df = merged_df.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    if start_date:
        df = df[df["date"] >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df["date"] <= pd.Timestamp(end_date)]

    all_dates = sorted(pd.to_datetime(df["date"].unique()))
    if not all_dates:
        return BacktestResult()

    capital = initial_capital
    open_trades: List[Trade] = []
    closed_trades: List[Trade] = []
    equity_log: List[dict] = []

    for day_idx, current_date in enumerate(all_dates):
        day_df = df[df["date"] == current_date]
        prices_today = {
            row["symbol"]: {"open": row["open"], "close": row["close"], "S_roc": row.get("S_roc", 0)}
            for _, row in day_df.iterrows()
        }

        fg_today = 50.0
        if fg_series is not None and current_date in fg_series.index:
            fg_today = float(fg_series[current_date])

        # Process exits on existing open trades
        still_open: List[Trade] = []
        for trade in open_trades:
            sym = trade.symbol
            if sym not in prices_today:
                still_open.append(trade)
                continue
            current_price = prices_today[sym]["close"]
            s_roc_today = prices_today[sym]["S_roc"]
            days_held = (current_date - trade.entry_date).days
            move = (current_price - trade.entry_price) / trade.entry_price

            if move <= -trade.stop_loss_pct:
                trade.exit_date = current_date
                trade.exit_price = trade.entry_price * (1 - trade.stop_loss_pct)
                trade.exit_reason = "stop_loss"
                trade.pnl_pct = -trade.stop_loss_pct
                closed_trades.append(trade)
            elif move >= trade.profit_target_pct:
                trade.exit_date = current_date
                trade.exit_price = current_price
                trade.exit_reason = "profit_target"
                trade.pnl_pct = move
                closed_trades.append(trade)
            elif s_roc_today > trade.social_exhaustion_threshold:
                trade.exit_date = current_date
                trade.exit_price = current_price
                trade.exit_reason = "social_exhaustion"
                trade.pnl_pct = move
                closed_trades.append(trade)
            elif days_held >= trade.max_hold_days:
                trade.exit_date = current_date
                trade.exit_price = current_price
                trade.exit_reason = "time_stop"
                trade.pnl_pct = move
                closed_trades.append(trade)
            else:
                still_open.append(trade)
        open_trades = still_open

        # F4: Skip new entries if portfolio value <= $1 (competition DQ risk).
        # Ensures we never use a sub-dollar portfolio as collateral for new positions.
        if capital <= 1.0:
            equity_log.append({"date": current_date, "nav": capital})
            continue

        # Generate signals on day T, enter at T+1 open
        if day_idx < len(all_dates) - 1 and fg_today > p.fg_floor:
            next_date = all_dates[day_idx + 1]
            candidates = []
            for _, row in day_df.iterrows():
                sym = row["symbol"]
                k_roc = float(row.get("K_roc", 0))
                s_roc = float(row.get("S_roc", 0))
                p_ret = float(row.get("P_ret", 0))
                lag = lag_model.get(sym)
                if k_roc <= p.threshold_K:
                    continue
                if s_roc >= p.threshold_S:
                    continue
                if abs(p_ret) >= p.threshold_P_entry:
                    continue
                if lag is None or lag.lag_KS_median_days < 1:
                    continue
                if any(t.symbol == sym for t in open_trades):
                    continue
                candidates.append((sym, k_roc))

            candidates.sort(key=lambda x: x[1], reverse=True)
            new_count = 0
            for sym, k_roc in candidates:
                if len(open_trades) >= p.max_positions or new_count >= 2:
                    break
                next_day_df = df[(df["date"] == next_date) & (df["symbol"] == sym)]
                if next_day_df.empty:
                    continue
                entry_price = float(next_day_df.iloc[0]["open"])
                if entry_price <= 0:
                    continue
                alloc = p.base_allocation_pct
                if k_roc > 5 * p.threshold_K:
                    alloc = min(0.07, alloc * 1.4)
                open_trades.append(
                    Trade(
                        symbol=sym,
                        entry_date=next_date,
                        entry_price=entry_price,
                        signal_date=current_date,
                        allocation_pct=alloc,
                        max_hold_days=p.max_hold_days,
                        stop_loss_pct=p.stop_loss_pct,
                        profit_target_pct=p.profit_target_pct,
                        social_exhaustion_threshold=p.social_exhaustion_multiplier * p.threshold_S,
                    )
                )
                new_count += 1
                # Deduct round-trip cost immediately at entry (position-size-weighted).
                # This bakes friction into NAV and the equity curve rather than only
                # adjusting annualized_return post-hoc, which previously allowed P&L
                # to appear overstated during the simulation.
                capital -= alloc * initial_capital * ROUND_TRIP_COST

        # Realize closed-trade PnL into capital exactly once
        for trade in closed_trades:
            if trade.exit_date == current_date:
                capital += trade.allocation_pct * initial_capital * (trade.pnl_pct or 0)

        # Mark-to-market NAV: realized capital + unrealized open PnL
        nav = capital
        for trade in open_trades:
            sym = trade.symbol
            if sym in prices_today:
                current_price = prices_today[sym]["close"]
                position_value = trade.allocation_pct * initial_capital
                nav += position_value * (current_price - trade.entry_price) / trade.entry_price
        equity_log.append({"date": current_date, "nav": nav})

    all_trades = closed_trades + [t for t in open_trades if t.is_closed]
    result = BacktestResult(trades=all_trades, equity_curve=pd.DataFrame(equity_log))
    return compute_metrics(result, initial_capital, all_dates)


def compute_metrics(result: BacktestResult, initial_capital: float, all_dates: list) -> BacktestResult:
    """Compute CAGR, Sharpe, Max DD, hit rate, win/loss, turnover-adjusted return."""
    if result.equity_curve.empty:
        return result

    ec = result.equity_curve.copy().set_index("date").sort_index()
    nav_series = ec["nav"]
    if len(nav_series) < 2:
        return result

    start_nav = initial_capital
    end_nav = float(nav_series.iloc[-1])
    days = (nav_series.index[-1] - nav_series.index[0]).days
    years = max(days / 365.25, 1 / 365)

    result.annualized_return = (end_nav / start_nav) ** (1 / years) - 1 if start_nav > 0 else 0.0
    result.cagr = result.annualized_return

    daily_returns = nav_series.pct_change().dropna()
    if len(daily_returns) > 1:
        vol = daily_returns.std()
        if vol > 0:
            result.sharpe = float(
                (daily_returns.mean() - RISK_FREE_RATE / 252) / vol * np.sqrt(252)
            )

    rolling_max = nav_series.cummax()
    drawdown = (nav_series - rolling_max) / rolling_max
    result.max_drawdown = float(drawdown.min())

    closed = [t for t in result.trades if t.pnl_pct is not None]
    if closed:
        result.total_trades = len(closed)
        wins = [t.pnl_pct for t in closed if (t.pnl_pct or 0) > 0]
        losses = [t.pnl_pct for t in closed if (t.pnl_pct or 0) <= 0]
        result.hit_rate = len(wins) / len(closed)
        result.avg_win = float(np.mean(wins)) if wins else 0.0
        result.avg_loss = float(np.mean(losses)) if losses else 0.0
        result.win_loss_ratio = abs(result.avg_win / result.avg_loss) if result.avg_loss != 0 else 0.0

    # Round-trip cost is already baked into the equity curve (deducted at entry above).
    # turnover_adj_return == annualized_return because NAV already reflects friction.
    result.turnover_adj_return = result.annualized_return
    return result


def generate_signals_by_date(
    merged_df: pd.DataFrame,
    lag_model: dict,
    threshold_K: float = 2.5,
    threshold_S: float = 1.5,
    threshold_P_entry: float = 0.03,
    fg_series: dict | None = None,
    fg_floor: int = 25,
    base_allocation_pct: float = 0.05,
) -> dict:
    """
    Generate daily signal maps from the merged_df panel.
    Returns {date_str: [signal_dicts]} for simulator consumption.
    """
    signals: dict = {}
    for date_val in merged_df["date"].unique():
        day_df = merged_df[merged_df["date"] == date_val]
        date_str = str(date_val)[:10]
        fg = float((fg_series or {}).get(date_str, 50))
        if fg <= fg_floor:
            continue
        day_signals = []
        for _, row in day_df.iterrows():
            sym = row["symbol"]
            k_roc = float(row.get("K_roc", 0))
            s_roc = float(row.get("S_roc", 0))
            p_ret = float(row.get("P_ret", 0))
            if k_roc <= threshold_K:
                continue
            if s_roc >= threshold_S:
                continue
            if abs(p_ret) >= threshold_P_entry:
                continue
            lag_stats = lag_model.get(sym)
            if lag_stats is None or lag_stats.lag_KS_median_days < 1:
                continue
            alloc = base_allocation_pct
            if k_roc > 5 * threshold_K:
                alloc = min(0.07, base_allocation_pct * 1.4)
            day_signals.append({
                "symbol": sym, "K_roc": k_roc, "S_roc": s_roc,
                "P_ret": p_ret, "allocation_pct": alloc,
            })
        if day_signals:
            signals[date_str] = day_signals
    return signals
