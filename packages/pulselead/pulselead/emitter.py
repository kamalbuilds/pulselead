"""
StrategySpec emitter: builds the structured JSON deliverable using pydantic v2.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from .lead_lag import LagStats


class StrategyParameters(BaseModel):
    threshold_K: float = 2.5
    threshold_S: float = 1.5
    threshold_P_entry: float = 0.03
    fg_floor: int = 25
    max_hold_days: int = 5
    stop_loss_pct: float = 0.08
    profit_target_pct: float = 0.10
    base_allocation_pct: float = 0.05
    max_positions: int = 6
    social_exhaustion_multiplier: float = 3.0
    cost_bps: int = 140


class PerTokenLag(BaseModel):
    lag_KS_median_days: float
    lag_KS_p25_days: float
    lag_SP_median_days: float
    lag_SP_p25_days: float
    cascade_validity_rate: float
    event_count: int


class ActiveSignal(BaseModel):
    token: str
    cmc_id: Optional[int] = None
    signal_date: str
    K_roc: float
    S_roc: float
    P_ret_24h: float
    lag_KS_estimate_days: float
    lag_SP_estimate_days: float
    entry_action: Literal["BUY_OPEN_T1"] = "BUY_OPEN_T1"
    exit_target_date: Optional[str] = None
    stop_loss_price: Optional[float] = None
    allocation_pct: float = 0.05
    confidence: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    ensemble_confidence: Optional[float] = None
    regime: Optional[str] = None
    surfaces_fired: Optional[List[str]] = None


class SuppressedSignal(BaseModel):
    token: str
    reason: str
    K_roc: float


class StrategySpec(BaseModel):
    skill: str = "pulselead"
    version: str = "1.0.0"
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    universe: List[str]
    parameters: StrategyParameters
    per_token_lags: Dict[str, PerTokenLag]
    active_signals: List[ActiveSignal]
    suppressed_signals: List[SuppressedSignal]
    data_note: Optional[str] = None


def compute_position_governor(current_drawdown: float, max_drawdown_limit: float = 0.26) -> float:
    """
    F5: Convex position-sizing governor.

    Returns a scaling factor in [0, 1] that shrinks position sizes as drawdown
    approaches the competition's 30% DQ limit (with a 4% internal buffer = 26%).

    governor = max(0.0, 1.0 - (current_dd / max_drawdown_limit) ** 2.5)

    At 0% drawdown: governor = 1.0 (full size)
    At 13% drawdown: governor ~= 0.82 (mild reduction)
    At 20% drawdown: governor ~= 0.56 (moderate reduction)
    At 26% drawdown: governor = 0.0 (no new positions)

    Args:
        current_drawdown: Peak-to-trough drawdown as a positive fraction (0.0 - 1.0)
        max_drawdown_limit: Internal stop threshold (default 0.26 = 4% buffer before 30% DQ)
    """
    if current_drawdown <= 0.0:
        return 1.0
    if current_drawdown >= max_drawdown_limit:
        return 0.0
    return float(max(0.0, 1.0 - (current_drawdown / max_drawdown_limit) ** 2.5))


def scan_active_signals(
    merged_df: pd.DataFrame,
    as_of_date: str,
    lag_model: Dict[str, LagStats],
    fg_value: float,
    params: StrategyParameters,
    cmc_id_map: Dict[str, int] | None = None,
    current_drawdown: float = 0.0,
) -> tuple[list[ActiveSignal], list[SuppressedSignal]]:
    """
    Scan merged_df for as_of_date to find entry signals and suppressed signals.

    Entry gate (all must hold):
      K_roc > threshold_K AND S_roc < threshold_S AND |P_ret| < threshold_P_entry
      AND fg_value > fg_floor AND token has measurable lag (lag_KS_median >= 1).
    """
    target_date = pd.Timestamp(as_of_date).normalize()
    day_df = merged_df[merged_df["date"] == target_date].copy()

    active: list[ActiveSignal] = []
    suppressed: list[SuppressedSignal] = []
    if day_df.empty:
        return active, suppressed

    fg_suppressed = fg_value <= params.fg_floor

    for _, row in day_df.iterrows():
        sym = row["symbol"]
        k_roc = float(row.get("K_roc", 0))
        if k_roc <= params.threshold_K:
            continue  # not a candidate

        s_roc = float(row.get("S_roc", 0))
        p_ret = float(row.get("P_ret", 0))
        close = float(row.get("close", 0))
        cmc_id = (cmc_id_map or {}).get(sym)
        lag_stats = lag_model.get(sym, LagStats(symbol=sym))

        if fg_suppressed:
            suppressed.append(SuppressedSignal(token=sym, reason="FG_below_floor", K_roc=round(k_roc, 3)))
            continue
        if s_roc >= params.threshold_S:
            suppressed.append(SuppressedSignal(token=sym, reason="social_already_spiked", K_roc=round(k_roc, 3)))
            continue
        if abs(p_ret) >= params.threshold_P_entry:
            suppressed.append(SuppressedSignal(token=sym, reason="price_already_moved", K_roc=round(k_roc, 3)))
            continue
        if lag_stats.lag_KS_median_days < 1:
            suppressed.append(SuppressedSignal(token=sym, reason="no_detectable_lag", K_roc=round(k_roc, 3)))
            continue

        if k_roc > 5 * params.threshold_K:
            confidence = "HIGH"
            allocation = min(0.07, params.base_allocation_pct * 1.4)
        elif k_roc > 2 * params.threshold_K:
            confidence = "MEDIUM"
            allocation = params.base_allocation_pct
        else:
            confidence = "LOW"
            allocation = params.base_allocation_pct * 0.7

        # F5: Apply convex position-sizing governor based on current drawdown
        governor = compute_position_governor(current_drawdown)
        allocation = round(allocation * governor, 4)

        hold_days = int(lag_stats.lag_SP_median_days + lag_stats.lag_KS_median_days)
        hold_days = max(1, min(hold_days, params.max_hold_days))
        exit_date = (target_date + pd.Timedelta(days=hold_days + 1)).strftime("%Y-%m-%d")
        stop_price = round(close * (1 - params.stop_loss_pct), 6) if close > 0 else None

        active.append(
            ActiveSignal(
                token=sym,
                cmc_id=cmc_id,
                signal_date=as_of_date,
                K_roc=round(k_roc, 4),
                S_roc=round(s_roc, 4),
                P_ret_24h=round(p_ret, 4),
                lag_KS_estimate_days=lag_stats.lag_KS_median_days,
                lag_SP_estimate_days=lag_stats.lag_SP_median_days,
                exit_target_date=exit_date,
                stop_loss_price=stop_price,
                allocation_pct=allocation,
                confidence=confidence,
            )
        )

    # Cap active signals at max_positions (strongest K_roc first)
    active.sort(key=lambda s: s.K_roc, reverse=True)
    if len(active) > params.max_positions:
        excess = active[params.max_positions:]
        active = active[: params.max_positions]
        for sig in excess:
            suppressed.append(
                SuppressedSignal(token=sig.token, reason="max_positions_reached", K_roc=sig.K_roc)
            )

    return active, suppressed


def build_strategy_spec(
    universe: list[str],
    lag_model: Dict[str, LagStats],
    active_signals: list[ActiveSignal],
    suppressed_signals: list[SuppressedSignal],
    params: StrategyParameters | None = None,
    data_note: str | None = None,
) -> StrategySpec:
    """Assemble the full StrategySpec pydantic model."""
    if params is None:
        params = StrategyParameters()

    per_token_lags: Dict[str, PerTokenLag] = {}
    for sym, stats in lag_model.items():
        per_token_lags[sym] = PerTokenLag(
            lag_KS_median_days=stats.lag_KS_median_days,
            lag_KS_p25_days=stats.lag_KS_p25_days,
            lag_SP_median_days=stats.lag_SP_median_days,
            lag_SP_p25_days=stats.lag_SP_p25_days,
            cascade_validity_rate=stats.cascade_validity_rate,
            event_count=stats.event_count,
        )

    return StrategySpec(
        universe=universe,
        parameters=params,
        per_token_lags=per_token_lags,
        active_signals=active_signals,
        suppressed_signals=suppressed_signals,
        data_note=data_note,
    )
