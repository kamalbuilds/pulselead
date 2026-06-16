"""
Lead-lag engine: event identification, lag measurement, cascade precedence check.
All functions operate on injected DataFrames — no external I/O.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class LagStats:
    """Per-token lag distribution derived from historical event matching."""
    symbol: str
    event_count: int = 0
    lag_KS_median_days: float = 2.0
    lag_KS_p25_days: float = 1.0
    lag_SP_median_days: float = 2.0
    lag_SP_p25_days: float = 1.0
    cascade_validity_rate: float = 0.0
    reverse_cascade_rate: float = 0.0

    def to_dict(self) -> dict:
        return {
            "lag_KS_median_days": round(self.lag_KS_median_days, 2),
            "lag_KS_p25_days": round(self.lag_KS_p25_days, 2),
            "lag_SP_median_days": round(self.lag_SP_median_days, 2),
            "lag_SP_p25_days": round(self.lag_SP_p25_days, 2),
            "cascade_validity_rate": round(self.cascade_validity_rate, 4),
            "event_count": self.event_count,
        }


_EVENT_COLS = ["date", "symbol", "K_roc", "S_roc", "P_ret", "close"]


def identify_kol_events(
    merged_df: pd.DataFrame,
    symbol: str,
    threshold_K: float = 2.5,
    cooldown_days: int = 3,
) -> pd.DataFrame:
    """
    Identify KOL spike events for a single token.
    An event is: K_roc[t] > threshold_K AND no spike in the prior cooldown_days rows.
    Returns one row per confirmed event.
    """
    df = merged_df[merged_df["symbol"] == symbol].copy().sort_values("date").reset_index(drop=True)
    if df.empty or "K_roc" not in df.columns:
        return pd.DataFrame(columns=_EVENT_COLS)

    events = []
    last_event_idx = -cooldown_days - 1
    for i, row in df.iterrows():
        if row["K_roc"] > threshold_K and (i - last_event_idx) > cooldown_days:
            events.append(row)
            last_event_idx = i

    if not events:
        return pd.DataFrame(columns=_EVENT_COLS)
    return pd.DataFrame(events).reset_index(drop=True)


def measure_lag_KS(
    events_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    symbol: str,
    threshold_S: float = 1.5,
    max_lag_days: int = 7,
) -> Tuple[List[int], List[int]]:
    """
    For each KOL spike event, find the forward lag (in rows/days) to the first
    social spike. Events with no social spike within max_lag_days are discarded.
    Returns: (lag_KS_list, surviving_event_positions_in_events_df)
    """
    df = merged_df[merged_df["symbol"] == symbol].copy().sort_values("date").reset_index(drop=True)
    dates = df["date"].tolist()

    lag_KS_list: List[int] = []
    valid_event_indices: List[int] = []

    for ei in range(len(events_df)):
        event_date = events_df.iloc[ei]["date"]
        try:
            start_pos = dates.index(event_date)
        except ValueError:
            continue
        for lag in range(1, max_lag_days + 1):
            pos = start_pos + lag
            if pos >= len(df):
                break
            if df.iloc[pos]["S_roc"] > threshold_S:
                lag_KS_list.append(lag)
                valid_event_indices.append(ei)
                break

    return lag_KS_list, valid_event_indices


def measure_lag_SP(
    events_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    symbol: str,
    lag_KS_list: List[int],
    valid_event_indices: List[int],
    threshold_S: float = 1.5,
    threshold_P: float = 0.05,
    max_lag_days: int = 5,
) -> Tuple[List[int], List[int]]:
    """
    For each event with a social spike, find the forward lag from the social spike
    to the first price move > threshold_P.
    Returns: (lag_SP_list, final_surviving_event_positions)
    """
    df = merged_df[merged_df["symbol"] == symbol].copy().sort_values("date").reset_index(drop=True)
    dates = df["date"].tolist()

    lag_SP_list: List[int] = []
    final_valid_indices: List[int] = []

    for ei_pos, ei in enumerate(valid_event_indices):
        event_date = events_df.iloc[ei]["date"]
        kol_lag = lag_KS_list[ei_pos]
        try:
            event_pos = dates.index(event_date)
        except ValueError:
            continue
        social_pos = event_pos + kol_lag
        if social_pos >= len(df):
            continue
        for lag in range(1, max_lag_days + 1):
            pos = social_pos + lag
            if pos >= len(df):
                break
            if df.iloc[pos]["P_ret"] > threshold_P:
                lag_SP_list.append(lag)
                final_valid_indices.append(ei)
                break

    return lag_SP_list, final_valid_indices


def granger_precedence_check(
    events_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    symbol: str,
    threshold_K: float = 2.5,
    threshold_S: float = 1.5,
    threshold_P: float = 0.03,
    max_look_forward: int = 7,
) -> Tuple[float, float]:
    """
    Directional precedence filter: for each KOL event, check whether K fires before
    S fires before P (valid K->S->P cascade).
    Returns: (cascade_validity_rate, reverse_cascade_rate).
    """
    df = merged_df[merged_df["symbol"] == symbol].copy().sort_values("date").reset_index(drop=True)
    dates = df["date"].tolist()

    valid_cascades = 0
    reverse_cascades = 0
    total = 0

    for ei in range(len(events_df)):
        event_date = events_df.iloc[ei]["date"]
        try:
            k_pos = dates.index(event_date)
        except ValueError:
            continue

        s_pos = None
        for look in range(1, max_look_forward + 1):
            p = k_pos + look
            if p < len(df) and df.iloc[p]["S_roc"] > threshold_S:
                s_pos = p
                break

        p_pos = None
        for look in range(1, max_look_forward + 1):
            p = k_pos + look
            if p < len(df) and df.iloc[p]["P_ret"] > threshold_P:
                p_pos = p
                break

        total += 1
        if s_pos is not None and p_pos is not None:
            if k_pos < s_pos < p_pos:
                valid_cascades += 1
            else:
                reverse_cascades += 1
        elif p_pos is not None and s_pos is None:
            reverse_cascades += 1

    if total == 0:
        return 0.0, 0.0
    return valid_cascades / total, reverse_cascades / total


def fit_lag_model(
    merged_df: pd.DataFrame,
    symbol: str,
    threshold_K: float = 2.5,
    threshold_S: float = 1.5,
    threshold_P: float = 0.05,
    min_events: int = 3,
) -> LagStats:
    """
    Compute the full per-token LagStats from historical data.
    Returns sensible defaults if there are fewer than min_events valid cascades.
    """
    stats = LagStats(symbol=symbol)

    events_df = identify_kol_events(merged_df, symbol, threshold_K)
    if events_df.empty:
        return stats

    lag_KS, valid_idx = measure_lag_KS(events_df, merged_df, symbol, threshold_S)
    if len(lag_KS) < min_events:
        stats.event_count = len(lag_KS)
        return stats

    lag_SP, final_idx = measure_lag_SP(
        events_df, merged_df, symbol, lag_KS, valid_idx, threshold_S, threshold_P
    )
    cascade_rate, reverse_rate = granger_precedence_check(
        events_df, merged_df, symbol, threshold_K, threshold_S, threshold_P
    )

    stats.event_count = len(final_idx) if final_idx else len(lag_KS)
    if lag_KS:
        stats.lag_KS_median_days = float(np.median(lag_KS))
        stats.lag_KS_p25_days = float(np.percentile(lag_KS, 25))
    if lag_SP:
        stats.lag_SP_median_days = float(np.median(lag_SP))
        stats.lag_SP_p25_days = float(np.percentile(lag_SP, 25))
    stats.cascade_validity_rate = cascade_rate
    stats.reverse_cascade_rate = reverse_rate
    return stats


def fit_thresholds(
    train_df: pd.DataFrame,
    symbols: List[str],
    threshold_K_grid: List[float] | None = None,
    threshold_S_grid: List[float] | None = None,
) -> Tuple[float, float]:
    """
    Grid-search (threshold_K, threshold_S) on training data.
    Maximizes cascade_validity_rate weighted by log event count
    (signal quality x frequency), the in-fold validation objective.
    """
    if threshold_K_grid is None:
        # Include lower thresholds (0.5, 1.0) so we detect events even on
        # volume-proxy signals which have less variance than real KOL post counts.
        threshold_K_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    if threshold_S_grid is None:
        threshold_S_grid = [0.5, 0.8, 1.0, 1.5, 2.0]

    best_score = -1.0
    best_K, best_S = 2.5, 1.5

    for tK in threshold_K_grid:
        for tS in threshold_S_grid:
            total_events = 0
            weighted_cascade = 0.0
            for sym in symbols:
                stats = fit_lag_model(train_df, sym, tK, tS)
                total_events += stats.event_count
                weighted_cascade += stats.cascade_validity_rate * stats.event_count
            if total_events > 0:
                avg_cascade = weighted_cascade / total_events
                score = avg_cascade * float(np.log1p(total_events))
                if score > best_score:
                    best_score = score
                    best_K, best_S = tK, tS

    return best_K, best_S
