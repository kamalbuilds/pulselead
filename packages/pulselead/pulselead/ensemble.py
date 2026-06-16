"""
Ensemble lead-lag fusion across multiple signal surfaces.
Surfaces: KOL mentions (K), social heat (S), trending rank ROC (T), news volume (N).
Each surface contributes its own lag-time estimate; the ensemble fuses them with
confidence weights derived from cascade validity rate + event count.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SurfaceLagStats:
    """Per-surface lag distribution to price move."""
    surface: str  # "kol", "social", "trending", "news"
    lag_to_price_median_days: float = 2.0
    lag_to_price_p25_days: float = 1.0
    cascade_validity_rate: float = 0.0
    event_count: int = 0
    confidence_weight: float = 0.0  # cascade_validity_rate * log1p(event_count)

    def to_dict(self) -> dict:
        return {
            "surface": self.surface,
            "lag_to_price_median_days": round(self.lag_to_price_median_days, 2),
            "lag_to_price_p25_days": round(self.lag_to_price_p25_days, 2),
            "cascade_validity_rate": round(self.cascade_validity_rate, 4),
            "event_count": self.event_count,
            "confidence_weight": round(self.confidence_weight, 4),
        }


@dataclass
class EnsembleLagModel:
    """Ensemble fusion of multiple surface lag estimates for a single token."""
    symbol: str
    surfaces: Dict[str, SurfaceLagStats] = field(default_factory=dict)
    fused_lag_median_days: float = 2.0
    fused_lag_p25_days: float = 1.0
    ensemble_confidence: float = 0.0
    total_event_count: int = 0

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "fused_lag_median_days": round(self.fused_lag_median_days, 2),
            "fused_lag_p25_days": round(self.fused_lag_p25_days, 2),
            "ensemble_confidence": round(self.ensemble_confidence, 4),
            "total_event_count": self.total_event_count,
            "surfaces": {k: v.to_dict() for k, v in self.surfaces.items()},
        }


def compute_trending_roc(ohlcv_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Trending rank ROC proxy using 7-day volume percentile rank change.
    Rank improvement (higher volume percentile) = positive trending_roc.
    Returns: [date, symbol, trending_roc]
    """
    cols = ["date", "symbol", "trending_roc"]
    df = ohlcv_df[ohlcv_df["symbol"] == symbol].copy().sort_values("date").reset_index(drop=True)
    if df.empty or "volume" not in df.columns:
        return pd.DataFrame(columns=cols)

    # 7-day rolling percentile rank of volume as trending proxy (bounded, no lookahead)
    df["vol_rank"] = df["volume"].rolling(7, min_periods=1).apply(
        lambda x: float(np.sum(x <= x[-1])) / len(x), raw=True
    )
    df["vol_rank_prev"] = df["vol_rank"].shift(1)
    df["trending_roc"] = (df["vol_rank"] - df["vol_rank_prev"]).fillna(0.0)
    return df[["date", "symbol", "trending_roc"]].reset_index(drop=True)


def compute_news_volume_accel(ohlcv_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    News volume proxy from price-range acceleration.

    Primary: intraday high-low spread ROC (wide ranges = high information flow).
    Fallback: when high/low are absent (e.g. a merged panel that only carries
    open/close/volume, or the CoinGecko free-tier history that lacks intraday OHLC),
    use the absolute close-to-close return acceleration as the range proxy. Both are
    documented proxies for the real CMC `/v3/content/posts/latest` news-volume surface.
    Returns: [date, symbol, news_volume_accel]
    """
    cols = ["date", "symbol", "news_volume_accel"]
    df = ohlcv_df[ohlcv_df["symbol"] == symbol].copy().sort_values("date").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=cols)

    if "high" in df.columns and "low" in df.columns:
        df["range"] = (df["high"] - df["low"]) / df["close"].clip(lower=1e-10)
    elif "P_ret" in df.columns:
        # Range proxy from |daily return| when no intraday OHLC is available.
        df["range"] = df["P_ret"].abs()
    elif "close" in df.columns:
        df["range"] = df["close"].pct_change().abs().fillna(0.0)
    else:
        return pd.DataFrame(columns=cols)

    df["range_ma5"] = df["range"].rolling(5, min_periods=1).mean()
    df["news_volume_accel"] = (df["range"] / df["range_ma5"].clip(lower=1e-10) - 1.0).fillna(0.0)
    return df[["date", "symbol", "news_volume_accel"]].reset_index(drop=True)


def fit_surface_lag(
    merged_df: pd.DataFrame,
    symbol: str,
    signal_col: str,
    threshold_signal: float,
    threshold_P: float = 0.05,
    max_lag_days: int = 7,
    min_events: int = 3,
    cooldown_days: int = 3,
) -> SurfaceLagStats:
    """
    Generic surface fitter: identifies spikes in signal_col, measures forward lag
    to P_ret > threshold_P. Computes cascade validity (signal fires before price).
    """
    surface_name = signal_col.lower().replace("_roc", "").replace("_accel", "")
    stats = SurfaceLagStats(surface=surface_name)

    df = merged_df[merged_df["symbol"] == symbol].copy().sort_values("date").reset_index(drop=True)
    if df.empty or signal_col not in df.columns or "P_ret" not in df.columns:
        return stats

    # Identify signal spikes with cooldown
    event_positions: List[int] = []
    last_event = -cooldown_days - 1
    for i in range(len(df)):
        val = float(df.iloc[i].get(signal_col, 0) or 0)
        if val > threshold_signal and (i - last_event) > cooldown_days:
            event_positions.append(i)
            last_event = i

    if not event_positions:
        return stats

    lags: List[int] = []
    valid_cascades = 0

    for event_pos in event_positions:
        # Forward scan for price move
        for lag in range(1, max_lag_days + 1):
            fwd = event_pos + lag
            if fwd >= len(df):
                break
            p_ret = float(df.iloc[fwd].get("P_ret", 0) or 0)
            if p_ret > threshold_P:
                lags.append(lag)
                valid_cascades += 1
                break

    stats.event_count = len(event_positions)
    if len(lags) < min_events:
        stats.confidence_weight = 0.0
        return stats

    stats.lag_to_price_median_days = float(np.median(lags))
    stats.lag_to_price_p25_days = float(np.percentile(lags, 25))
    stats.cascade_validity_rate = valid_cascades / len(event_positions)
    stats.confidence_weight = stats.cascade_validity_rate * float(np.log1p(len(lags)))
    return stats


def fit_ensemble_model(
    merged_df: pd.DataFrame,
    symbol: str,
    surfaces: Optional[Dict[str, Tuple[str, float]]] = None,
    threshold_P: float = 0.05,
) -> EnsembleLagModel:
    """
    Fit ensemble model across all surfaces for a single token.

    surfaces: {"surface_name": (signal_col, threshold)} — default covers K/S/trending/news.
    Fused lag = confidence-weighted average of per-surface lag medians.
    ensemble_confidence = normalized mean of confidence weights (0-1).
    """
    if surfaces is None:
        surfaces = {
            "kol": ("K_roc", 2.5),
            "social": ("S_roc", 1.5),
            "trending": ("trending_roc", 0.5),
            "news": ("news_volume_accel", 0.8),
        }

    model = EnsembleLagModel(symbol=symbol)
    total_events = 0

    for surface_name, (signal_col, threshold) in surfaces.items():
        sls = fit_surface_lag(
            merged_df, symbol, signal_col, threshold, threshold_P
        )
        sls.surface = surface_name
        model.surfaces[surface_name] = sls
        total_events += sls.event_count

    model.total_event_count = total_events

    # Compute fused lag: confidence-weighted average
    weights = [s.confidence_weight for s in model.surfaces.values()]
    lags_median = [s.lag_to_price_median_days for s in model.surfaces.values()]
    lags_p25 = [s.lag_to_price_p25_days for s in model.surfaces.values()]

    total_weight = sum(weights)
    if total_weight > 0:
        model.fused_lag_median_days = float(
            sum(w * l for w, l in zip(weights, lags_median)) / total_weight
        )
        model.fused_lag_p25_days = float(
            sum(w * l for w, l in zip(weights, lags_p25)) / total_weight
        )
        # Normalize confidence to [0, 1] using max possible weight per surface
        max_possible_weight = len(surfaces) * float(np.log1p(max(total_events, 1)))
        model.ensemble_confidence = min(1.0, total_weight / max(max_possible_weight, 1e-9))
    else:
        model.fused_lag_median_days = 2.0
        model.fused_lag_p25_days = 1.0
        model.ensemble_confidence = 0.0

    return model


def _count_surface_agreements(
    row: pd.Series,
    surfaces_thresholds: Dict[str, Tuple[str, float]],
) -> Tuple[int, List[str]]:
    """Count how many surfaces show elevated signal in a row."""
    fired: List[str] = []
    for surface_name, (col, threshold) in surfaces_thresholds.items():
        if col in row.index:
            val = float(row.get(col, 0) or 0)
            if val > threshold * 0.5:
                fired.append(surface_name)
    return len(fired), fired


def scan_ensemble_signals(
    merged_df: pd.DataFrame,
    as_of_date: str,
    ensemble_models: Dict[str, "EnsembleLagModel"],
    fg_value: float,
    params: "StrategyParameters",
    cmc_id_map: Optional[Dict[str, int]] = None,
) -> Tuple[list, list]:
    """
    Scan merged_df for as_of_date using ensemble surface agreement as entry gate.

    Entry gate:
      - K_roc > threshold_K (primary gate must fire)
      - At least 2 surfaces show elevated signal (>= 0.5x threshold)
      - S_roc < threshold_S (social not yet fully spiked)
      - |P_ret| < threshold_P_entry (price not yet moved)
      - fg_value > fg_floor

    Confidence:
      - HIGH: 3+ surfaces agree
      - MEDIUM: 2 surfaces agree
      - LOW: only K fires (single surface, below ensemble threshold — suppressed by default)
    """
    from .emitter import ActiveSignal, SuppressedSignal

    target_date = pd.Timestamp(as_of_date).normalize()
    day_df = merged_df[merged_df["date"] == target_date].copy()

    active: List[ActiveSignal] = []
    suppressed: List["SuppressedSignal"] = []

    if day_df.empty:
        return active, suppressed

    fg_suppressed = fg_value <= params.fg_floor

    surfaces_thresholds: Dict[str, Tuple[str, float]] = {
        "kol": ("K_roc", params.threshold_K),
        "social": ("S_roc", params.threshold_S),
        "trending": ("trending_roc", 0.5),
        "news": ("news_volume_accel", 0.8),
    }

    for _, row in day_df.iterrows():
        sym = str(row["symbol"])
        k_roc = float(row.get("K_roc", 0) or 0)

        if k_roc <= params.threshold_K:
            continue

        s_roc = float(row.get("S_roc", 0) or 0)
        p_ret = float(row.get("P_ret", 0) or 0)
        close = float(row.get("close", 0) or 0)
        cmc_id = (cmc_id_map or {}).get(sym)
        ensemble = ensemble_models.get(sym)

        if fg_suppressed:
            suppressed.append(
                SuppressedSignal(token=sym, reason="FG_below_floor", K_roc=round(k_roc, 3))
            )
            continue

        if s_roc >= params.threshold_S:
            suppressed.append(
                SuppressedSignal(token=sym, reason="social_already_spiked", K_roc=round(k_roc, 3))
            )
            continue

        if abs(p_ret) >= params.threshold_P_entry:
            suppressed.append(
                SuppressedSignal(token=sym, reason="price_already_moved", K_roc=round(k_roc, 3))
            )
            continue

        # Ensemble surface agreement count
        n_surfaces, fired_surfaces = _count_surface_agreements(row, surfaces_thresholds)

        if n_surfaces < 2:
            suppressed.append(
                SuppressedSignal(
                    token=sym,
                    reason="insufficient_surface_agreement",
                    K_roc=round(k_roc, 3),
                )
            )
            continue

        # Determine lag estimate from ensemble or fallback
        if ensemble and ensemble.total_event_count > 0:
            lag_KS = ensemble.fused_lag_median_days
            lag_SP = ensemble.fused_lag_median_days
        else:
            lag_KS = 2.0
            lag_SP = 2.0

        if lag_KS < 1:
            suppressed.append(
                SuppressedSignal(token=sym, reason="no_detectable_lag", K_roc=round(k_roc, 3))
            )
            continue

        # Confidence from surface count
        if n_surfaces >= 3:
            confidence = "HIGH"
            allocation = min(0.07, params.base_allocation_pct * 1.4)
        elif n_surfaces == 2:
            confidence = "MEDIUM"
            allocation = params.base_allocation_pct
        else:
            confidence = "LOW"
            allocation = params.base_allocation_pct * 0.7

        hold_days = max(1, min(int(lag_KS + lag_SP), params.max_hold_days))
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
                lag_KS_estimate_days=round(lag_KS, 2),
                lag_SP_estimate_days=round(lag_SP, 2),
                exit_target_date=exit_date,
                stop_loss_price=stop_price,
                allocation_pct=round(allocation, 4),
                confidence=confidence,
                ensemble_confidence=round(ensemble.ensemble_confidence, 4) if ensemble else None,
                surfaces_fired=fired_surfaces,
            )
        )

    # Cap at max_positions
    active.sort(key=lambda s: s.K_roc, reverse=True)
    if len(active) > params.max_positions:
        excess = active[params.max_positions:]
        active = active[: params.max_positions]
        for sig in excess:
            from .emitter import SuppressedSignal as SS
            suppressed.append(SS(token=sig.token, reason="max_positions_reached", K_roc=sig.K_roc))

    return active, suppressed
