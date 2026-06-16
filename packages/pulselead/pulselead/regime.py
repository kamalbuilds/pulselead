"""
Regime overlay: gates signals by F&G + market regime.
BULL (F&G > 55), NEUTRAL (25-55), BEAR (F&G < 25), EXTREME_FEAR (F&G < 15).
Also gates by BTC dominance trend: rising BTC dom = risk-off = downgrade regime one level.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class MarketRegime(str, Enum):
    BULL = "BULL"
    NEUTRAL = "NEUTRAL"
    BEAR = "BEAR"
    EXTREME_FEAR = "EXTREME_FEAR"


_REGIME_ORDER = [
    MarketRegime.BULL,
    MarketRegime.NEUTRAL,
    MarketRegime.BEAR,
    MarketRegime.EXTREME_FEAR,
]


def classify_regime(
    fg_value: float,
    btc_dominance: Optional[float] = None,
    btc_dom_7d_delta: Optional[float] = None,
) -> MarketRegime:
    """
    Classify market regime from Fear & Greed value and optional BTC dominance delta.

    F&G < 15  -> EXTREME_FEAR
    F&G < 25  -> BEAR
    F&G < 55  -> NEUTRAL
    F&G >= 55 -> BULL

    If btc_dom_7d_delta > 2.0 (BTC dominance rising fast = risk-off flow),
    downgrade one level (BULL->NEUTRAL, NEUTRAL->BEAR, BEAR->EXTREME_FEAR).
    """
    if fg_value < 15:
        base = MarketRegime.EXTREME_FEAR
    elif fg_value < 25:
        base = MarketRegime.BEAR
    elif fg_value < 55:
        base = MarketRegime.NEUTRAL
    else:
        base = MarketRegime.BULL

    if btc_dom_7d_delta is not None and btc_dom_7d_delta > 2.0:
        idx = _REGIME_ORDER.index(base)
        idx = min(idx + 1, len(_REGIME_ORDER) - 1)
        base = _REGIME_ORDER[idx]

    return base


@dataclass
class RegimeConfig:
    signal_scale: Dict[str, float] = field(default_factory=dict)
    allocation_scale: Dict[str, float] = field(default_factory=dict)
    max_positions_scale: Dict[str, int] = field(default_factory=dict)


DEFAULT_REGIME_CONFIG = RegimeConfig(
    signal_scale={
        "BULL": 1.0,
        "NEUTRAL": 0.8,
        "BEAR": 0.5,
        "EXTREME_FEAR": 0.0,
    },
    allocation_scale={
        "BULL": 1.0,
        "NEUTRAL": 0.8,
        "BEAR": 0.5,
        "EXTREME_FEAR": 0.0,
    },
    max_positions_scale={
        "BULL": 6,
        "NEUTRAL": 4,
        "BEAR": 2,
        "EXTREME_FEAR": 0,
    },
)


def apply_regime_overlay(
    signals: list,
    suppressed: list,
    regime: MarketRegime,
    regime_config: Optional[RegimeConfig] = None,
    params: Optional[object] = None,
) -> Tuple[list, list]:
    """
    Apply regime config to filter and scale active signals.

    - EXTREME_FEAR: all signals suppressed with reason "regime_EXTREME_FEAR"
    - BEAR: keep fraction per signal_scale, scale allocation by allocation_scale
    - NEUTRAL/BULL: scale allocation, cap positions at max_positions_scale
    """
    from .emitter import SuppressedSignal

    if regime_config is None:
        regime_config = DEFAULT_REGIME_CONFIG

    regime_key = regime.value
    signal_scale = regime_config.signal_scale.get(regime_key, 1.0)
    alloc_scale = regime_config.allocation_scale.get(regime_key, 1.0)
    max_pos = regime_config.max_positions_scale.get(regime_key, 6)

    if signal_scale == 0.0:
        new_suppressed = list(suppressed)
        for sig in signals:
            new_suppressed.append(
                SuppressedSignal(
                    token=sig.token,
                    reason=f"regime_{regime_key}",
                    K_roc=sig.K_roc,
                )
            )
        return [], new_suppressed

    # Scale allocation and cap positions
    scaled = []
    for sig in signals:
        sig_copy = sig.model_copy(update={"allocation_pct": round(sig.allocation_pct * alloc_scale, 4)})
        scaled.append(sig_copy)

    # Reduce signal count by signal_scale (keep top fraction by K_roc)
    keep_n = max(1, round(len(scaled) * signal_scale))
    keep_n = min(keep_n, max_pos)

    new_suppressed = list(suppressed)
    if len(scaled) > keep_n:
        dropped = scaled[keep_n:]
        scaled = scaled[:keep_n]
        for sig in dropped:
            new_suppressed.append(
                SuppressedSignal(
                    token=sig.token,
                    reason=f"regime_{regime_key}_reduced",
                    K_roc=sig.K_roc,
                )
            )

    return scaled, new_suppressed


def build_regime_series(
    fg_values: Dict[str, float],
    btc_dom_values: Optional[Dict[str, float]] = None,
) -> Dict[str, MarketRegime]:
    """
    Build date->MarketRegime mapping from date->fg_value dict.
    Optionally uses btc_dom_values for downgrade logic.
    btc_dom_7d_delta is approximated as the 7-day difference in BTC dominance.
    """
    dates = sorted(fg_values.keys())
    result: Dict[str, MarketRegime] = {}

    for i, d in enumerate(dates):
        fg = float(fg_values[d])
        btc_dom_delta = None
        if btc_dom_values and d in btc_dom_values and i >= 7:
            prev_date = dates[i - 7]
            if prev_date in btc_dom_values:
                btc_dom_delta = float(btc_dom_values[d]) - float(btc_dom_values[prev_date])
        result[d] = classify_regime(fg, btc_dom_7d_delta=btc_dom_delta)

    return result
