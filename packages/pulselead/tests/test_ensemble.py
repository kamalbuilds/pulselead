"""Tests for pulselead/ensemble.py — multi-surface ensemble lead-lag fusion."""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pulselead.ensemble import (
    EnsembleLagModel,
    SurfaceLagStats,
    compute_news_volume_accel,
    compute_trending_roc,
    fit_ensemble_model,
    fit_surface_lag,
    scan_ensemble_signals,
)
from pulselead.emitter import StrategyParameters
from pulselead.lead_lag import LagStats


def _make_ohlcv(n: int = 60, symbol: str = "BNB", seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    start = date(2024, 1, 1)
    dates = [pd.Timestamp(start + timedelta(days=i)) for i in range(n)]
    prices = np.cumprod(1 + np.random.normal(0.001, 0.02, n)) * 300.0
    return pd.DataFrame({
        "date": dates,
        "symbol": symbol,
        "open": prices * 0.99,
        "high": prices * 1.03,
        "low": prices * 0.97,
        "close": prices,
        "volume": np.random.uniform(1e7, 5e8, n),
    })


def _make_merged_with_surfaces(n: int = 80, symbol: str = "BNB") -> pd.DataFrame:
    """Panel with K_roc, S_roc, P_ret, trending_roc, news_volume_accel."""
    ohlcv = _make_ohlcv(n, symbol)
    from pulselead.roc import compute_P_ret
    price_roc = compute_P_ret(ohlcv)
    # Inject spikes at known positions for K and social
    k_roc = np.zeros(n)
    s_roc = np.zeros(n)
    for idx in [10, 30, 50, 65]:
        if idx < n:
            k_roc[idx] = 5.0
        if idx + 2 < n:
            s_roc[idx + 2] = 3.0
        if idx + 4 < n:
            price_roc.loc[price_roc.index[idx + 4], "P_ret"] = 0.08
    price_roc["K_roc"] = k_roc
    price_roc["S_roc"] = s_roc
    # Add trending and news proxies
    t_df = compute_trending_roc(ohlcv, symbol)
    n_df = compute_news_volume_accel(ohlcv, symbol)
    merged = price_roc.merge(t_df[["date", "symbol", "trending_roc"]], on=["date", "symbol"], how="left")
    merged = merged.merge(n_df[["date", "symbol", "news_volume_accel"]], on=["date", "symbol"], how="left")
    merged["trending_roc"] = merged["trending_roc"].fillna(0.0)
    merged["news_volume_accel"] = merged["news_volume_accel"].fillna(0.0)
    return merged


class TestSurfaceLagStats:
    def test_confidence_weight_zero_when_no_events(self):
        s = SurfaceLagStats(surface="kol", event_count=0, cascade_validity_rate=0.0)
        assert s.confidence_weight == 0.0

    def test_to_dict_serializable(self):
        s = SurfaceLagStats(
            surface="social",
            lag_to_price_median_days=2.5,
            cascade_validity_rate=0.6,
            event_count=8,
            confidence_weight=0.55,
        )
        d = s.to_dict()
        assert json.dumps(d)  # JSON serializable
        assert d["surface"] == "social"
        assert d["event_count"] == 8

    def test_to_dict_has_required_keys(self):
        s = SurfaceLagStats(surface="trending")
        d = s.to_dict()
        for key in ["surface", "lag_to_price_median_days", "cascade_validity_rate", "event_count", "confidence_weight"]:
            assert key in d


class TestComputeTrendingRoc:
    def test_returns_df_with_correct_columns(self):
        ohlcv = _make_ohlcv()
        result = compute_trending_roc(ohlcv, "BNB")
        assert set(["date", "symbol", "trending_roc"]).issubset(result.columns)

    def test_no_nan_in_output(self):
        ohlcv = _make_ohlcv()
        result = compute_trending_roc(ohlcv, "BNB")
        assert not result["trending_roc"].isna().any()

    def test_empty_input_returns_empty(self):
        empty = pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])
        result = compute_trending_roc(empty, "BNB")
        assert len(result) == 0
        assert "trending_roc" in result.columns

    def test_wrong_symbol_returns_empty(self):
        ohlcv = _make_ohlcv(symbol="BNB")
        result = compute_trending_roc(ohlcv, "CAKE")
        assert len(result) == 0


class TestComputeNewsVolumeAccel:
    def test_returns_df_with_correct_columns(self):
        ohlcv = _make_ohlcv()
        result = compute_news_volume_accel(ohlcv, "BNB")
        assert set(["date", "symbol", "news_volume_accel"]).issubset(result.columns)

    def test_no_nan_in_output(self):
        ohlcv = _make_ohlcv()
        result = compute_news_volume_accel(ohlcv, "BNB")
        assert not result["news_volume_accel"].isna().any()

    def test_empty_returns_empty(self):
        empty = pd.DataFrame(columns=["date", "symbol", "high", "low", "close"])
        result = compute_news_volume_accel(empty, "BNB")
        assert len(result) == 0


class TestFitSurfaceLag:
    def test_returns_surface_lag_stats(self):
        panel = _make_merged_with_surfaces()
        result = fit_surface_lag(panel, "BNB", "K_roc", threshold_signal=2.5, min_events=1)
        assert isinstance(result, SurfaceLagStats)
        assert result.event_count >= 0

    def test_min_events_guard_returns_zero_confidence(self):
        panel = _make_merged_with_surfaces(n=15)
        result = fit_surface_lag(panel, "BNB", "K_roc", threshold_signal=2.5, min_events=20)
        assert result.confidence_weight == 0.0

    def test_missing_column_returns_default(self):
        panel = _make_merged_with_surfaces()
        result = fit_surface_lag(panel, "BNB", "nonexistent_col", threshold_signal=1.0)
        assert result.event_count == 0
        assert result.confidence_weight == 0.0

    def test_known_spike_detects_events(self):
        panel = _make_merged_with_surfaces()
        result = fit_surface_lag(panel, "BNB", "K_roc", threshold_signal=2.5, min_events=1)
        assert result.event_count >= 2


class TestFitEnsembleModel:
    def test_returns_ensemble_lag_model(self):
        panel = _make_merged_with_surfaces()
        model = fit_ensemble_model(panel, "BNB")
        assert isinstance(model, EnsembleLagModel)
        assert model.symbol == "BNB"

    def test_surfaces_populated(self):
        panel = _make_merged_with_surfaces()
        model = fit_ensemble_model(panel, "BNB")
        assert len(model.surfaces) > 0
        assert "kol" in model.surfaces

    def test_ensemble_confidence_in_range(self):
        panel = _make_merged_with_surfaces()
        model = fit_ensemble_model(panel, "BNB")
        assert 0.0 <= model.ensemble_confidence <= 1.0

    def test_fused_lag_positive(self):
        panel = _make_merged_with_surfaces()
        model = fit_ensemble_model(panel, "BNB")
        assert model.fused_lag_median_days > 0

    def test_to_dict_json_serializable(self):
        panel = _make_merged_with_surfaces()
        model = fit_ensemble_model(panel, "BNB")
        d = model.to_dict()
        assert json.dumps(d)
        assert d["symbol"] == "BNB"
        assert "surfaces" in d

    def test_custom_surfaces(self):
        panel = _make_merged_with_surfaces()
        model = fit_ensemble_model(
            panel, "BNB",
            surfaces={"kol": ("K_roc", 2.5), "social": ("S_roc", 1.5)},
        )
        assert set(model.surfaces.keys()) == {"kol", "social"}


class TestScanEnsembleSignals:
    def test_fires_signal_when_two_surfaces_agree(self):
        today = date(2024, 3, 10)
        panel = pd.DataFrame({
            "date": [pd.Timestamp(today)],
            "symbol": ["BNB"],
            "K_roc": [4.0],
            "S_roc": [0.8],  # > 0.5 * threshold_S(1.5) = 0.75 -> second surface fires
            "P_ret": [0.01],
            "close": [300.0],
            "open": [298.0],
            "volume": [1e8],
            "trending_roc": [0.6],  # > 0.5 * 0.5 = 0.25
            "news_volume_accel": [0.9],
        })
        em = EnsembleLagModel(
            symbol="BNB",
            surfaces={"kol": SurfaceLagStats("kol", 2.0, 1.0, 0.6, 5, 0.4)},
            fused_lag_median_days=2.0,
            ensemble_confidence=0.5,
            total_event_count=5,
        )
        params = StrategyParameters(threshold_K=2.5, threshold_S=1.5)
        active, suppressed = scan_ensemble_signals(
            panel, today.isoformat(), {"BNB": em}, fg_value=60.0, params=params, cmc_id_map=None
        )
        assert len(active) >= 1
        assert active[0].token == "BNB"

    def test_suppressed_when_price_moved(self):
        today = date(2024, 3, 10)
        panel = pd.DataFrame({
            "date": [pd.Timestamp(today)],
            "symbol": ["BNB"],
            "K_roc": [4.0],
            "S_roc": [0.8],
            "P_ret": [0.06],  # > threshold_P_entry -> suppressed
            "close": [300.0],
            "open": [298.0],
            "volume": [1e8],
            "trending_roc": [0.6],
            "news_volume_accel": [0.9],
        })
        em = EnsembleLagModel(symbol="BNB", total_event_count=5)
        params = StrategyParameters(threshold_K=2.5)
        active, suppressed = scan_ensemble_signals(
            panel, today.isoformat(), {"BNB": em}, 60.0, params, None
        )
        assert len(active) == 0
        assert any(s.reason == "price_already_moved" for s in suppressed)

    def test_suppressed_when_only_k_fires(self):
        today = date(2024, 3, 10)
        panel = pd.DataFrame({
            "date": [pd.Timestamp(today)],
            "symbol": ["BNB"],
            "K_roc": [4.0],
            "S_roc": [0.1],  # < 0.5 * threshold_S -> no second surface
            "P_ret": [0.01],
            "close": [300.0],
            "open": [298.0],
            "volume": [1e8],
            "trending_roc": [0.1],  # too low
            "news_volume_accel": [0.1],  # too low
        })
        em = EnsembleLagModel(symbol="BNB", total_event_count=5)
        params = StrategyParameters(threshold_K=2.5, threshold_S=1.5)
        active, suppressed = scan_ensemble_signals(
            panel, today.isoformat(), {"BNB": em}, 60.0, params, None
        )
        assert len(active) == 0
        assert any(s.reason == "insufficient_surface_agreement" for s in suppressed)
