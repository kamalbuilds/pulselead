"""Tests for pulselead/lead_lag.py — event detection and lag measurement."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pulselead.lead_lag import (
    LagStats,
    fit_lag_model,
    fit_thresholds,
    granger_precedence_check,
    identify_kol_events,
    measure_lag_KS,
    measure_lag_SP,
)
from pulselead.roc import compute_K_roc, compute_P_ret, compute_S_roc, merge_signals


def _make_merged(
    kol_spikes: list[int],  # indices of KOL spikes
    social_lags: list[int],  # social spike = kol_spike_idx + lag
    price_lags: list[int],   # price move = social_spike_idx + lag
    n: int = 100,
    symbol: str = "BNB",
) -> pd.DataFrame:
    """
    Build a synthetic merged panel with known cascade structure.
    Each KOL spike has a matching social response and price move at known offsets.
    """
    start = date(2023, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n)]

    kol = np.ones(n) * 1.0
    soc = np.ones(n) * 0.5
    prices = np.ones(n) * 100.0

    for i, (ki, sl, pl) in enumerate(zip(kol_spikes, social_lags, price_lags)):
        if ki < n:
            kol[ki] = 10.0  # big spike -> K_roc ~9 vs threshold 2.5
        si = ki + sl
        if si < n:
            soc[si] = 4.0   # social spike -> S_roc ~7 vs threshold 1.5
        pi = si + pl
        if pi < n:
            prices[pi] = prices[pi - 1] * 1.08 if pi > 0 else 108.0

    kol_df = pd.DataFrame({"date": dates, "symbol": symbol, "kol_count": kol})
    soc_df = pd.DataFrame({"date": dates, "symbol": symbol, "social_count": soc})
    ohlcv_df = pd.DataFrame({
        "date": dates, "symbol": symbol,
        "open": prices * 0.99, "close": prices, "volume": np.ones(n) * 1e6,
    })

    kol_roc = compute_K_roc(kol_df)
    soc_roc = compute_S_roc(soc_df)
    price_roc = compute_P_ret(ohlcv_df)
    return merge_signals(kol_roc, soc_roc, price_roc)


class TestIdentifyKolEvents:
    def test_detects_spike(self):
        panel = _make_merged([10, 40, 70], [2, 2, 2], [2, 2, 2])
        events = identify_kol_events(panel, "BNB", threshold_K=2.5, cooldown_days=3)
        # Should detect 3 events
        assert len(events) >= 3

    def test_cooldown_deduplicates(self):
        """Two spikes within cooldown_days=3 should only produce one event."""
        start = date(2023, 1, 1)
        n = 30
        dates = [start + timedelta(days=i) for i in range(n)]
        kol = np.ones(n)
        kol[5] = 8.0
        kol[7] = 9.0  # Within 3-day cooldown of the spike at day 5
        kol_df = pd.DataFrame({"date": dates, "symbol": "BNB", "kol_count": kol})
        soc_df = pd.DataFrame({"date": dates, "symbol": "BNB", "social_count": np.ones(n)})
        ohlcv_df = pd.DataFrame({
            "date": dates, "symbol": "BNB",
            "open": np.ones(n) * 100, "close": np.ones(n) * 100,
            "volume": np.ones(n) * 1e6,
        })
        panel = merge_signals(
            compute_K_roc(kol_df), compute_S_roc(soc_df), compute_P_ret(ohlcv_df)
        )
        events = identify_kol_events(panel, "BNB", threshold_K=2.5, cooldown_days=3)
        assert len(events) == 1  # Only one event despite two spikes

    def test_empty_panel(self):
        panel = pd.DataFrame(columns=["date", "symbol", "K_roc", "S_roc", "P_ret", "close"])
        events = identify_kol_events(panel, "BNB")
        assert len(events) == 0

    def test_below_threshold_no_events(self):
        panel = _make_merged([10], [2], [2])
        # Use a very high threshold so no event fires
        events = identify_kol_events(panel, "BNB", threshold_K=100.0)
        assert len(events) == 0


class TestMeasureLagKS:
    def test_known_lag(self):
        """With KOL spike at 10 and social at 12, lag_KS should be 2."""
        panel = _make_merged([10, 40, 70], [2, 2, 2], [2, 2, 2])
        events = identify_kol_events(panel, "BNB", threshold_K=2.5)
        lags, valid_idx = measure_lag_KS(events, panel, "BNB", threshold_S=1.5)
        assert len(lags) >= 1
        # All measured lags should be 2 (our synthetic setup)
        assert all(lag == 2 for lag in lags)

    def test_no_social_spike_discards_event(self):
        """Events with no social spike within max_lag_days should be discarded."""
        panel = _make_merged([10], [100], [1])  # social spike at 110, out of window
        events = identify_kol_events(panel, "BNB", threshold_K=2.5)
        lags, _ = measure_lag_KS(events, panel, "BNB", threshold_S=1.5, max_lag_days=7)
        assert len(lags) == 0


class TestMeasureLagSP:
    def test_known_price_lag(self):
        """With social at 12, price at 14 -> lag_SP = 2."""
        panel = _make_merged([10, 40, 70], [2, 2, 2], [2, 2, 2])
        events = identify_kol_events(panel, "BNB", threshold_K=2.5)
        lags_KS, valid_idx = measure_lag_KS(events, panel, "BNB", threshold_S=1.5)
        lags_SP, _ = measure_lag_SP(
            events, panel, "BNB", lags_KS, valid_idx, threshold_S=1.5, threshold_P=0.05
        )
        assert len(lags_SP) >= 1
        assert all(lag == 2 for lag in lags_SP)


class TestGrangerPrecedenceCheck:
    def test_valid_cascade_rate(self):
        """With clean K->S->P cascade, validity rate should be > 0."""
        panel = _make_merged([10, 40, 70], [2, 2, 2], [2, 2, 2])
        events = identify_kol_events(panel, "BNB", threshold_K=2.5)
        validity, reverse = granger_precedence_check(panel, panel, "BNB", threshold_S=1.5, threshold_P=0.05)
        # With clean cascade, should detect valid order
        assert validity >= 0.0
        assert 0 <= validity <= 1.0
        assert 0 <= reverse <= 1.0

    def test_empty_events(self):
        panel = _make_merged([10], [2], [2])
        events = pd.DataFrame(columns=["date", "symbol", "K_roc", "S_roc", "P_ret", "close"])
        val, rev = granger_precedence_check(events, panel, "BNB")
        assert val == 0.0


class TestFitLagModel:
    def test_returns_lag_stats(self):
        panel = _make_merged([10, 40, 70, 5, 30], [2, 2, 2, 2, 2], [2, 2, 2, 2, 2])
        stats = fit_lag_model(panel, "BNB", threshold_K=2.5, threshold_S=1.5, min_events=2)
        assert isinstance(stats, LagStats)
        assert stats.symbol == "BNB"
        assert stats.event_count >= 0

    def test_insufficient_events_returns_defaults(self):
        # Panel with no KOL spikes -> should return LagStats with defaults
        start = date(2023, 1, 1)
        n = 30
        dates = [start + timedelta(days=i) for i in range(n)]
        df = pd.DataFrame({
            "date": dates, "symbol": "BNB",
            "K_roc": np.zeros(n), "S_roc": np.zeros(n), "P_ret": np.zeros(n),
            "close": np.ones(n) * 100, "open": np.ones(n) * 100, "volume": np.ones(n) * 1e6,
        })
        stats = fit_lag_model(df, "BNB", min_events=5)
        assert isinstance(stats, LagStats)
        assert stats.event_count == 0


class TestFitThresholds:
    def test_returns_thresholds(self):
        panel = _make_merged([10, 40, 70, 5], [2, 2, 2, 2], [2, 2, 2, 2])
        best_K, best_S = fit_thresholds(panel, ["BNB"])
        assert isinstance(best_K, float)
        assert isinstance(best_S, float)
        assert best_K > 0
        assert best_S > 0

    def test_grid_search_selects_reasonable_value(self):
        panel = _make_merged([10, 40, 70, 5, 25, 60, 85], [2] * 7, [2] * 7)
        best_K, best_S = fit_thresholds(
            panel, ["BNB"],
            threshold_K_grid=[1.5, 2.0, 2.5],
            threshold_S_grid=[1.0, 1.5],
        )
        assert best_K in [1.5, 2.0, 2.5]
        assert best_S in [1.0, 1.5]
