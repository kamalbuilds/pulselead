"""Tests for pulselead/emitter.py — StrategySpec assembly and signal scanning."""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pulselead.emitter import (
    ActiveSignal,
    StrategyParameters,
    StrategySpec,
    SuppressedSignal,
    build_strategy_spec,
    scan_active_signals,
)
from pulselead.lead_lag import LagStats


@pytest.fixture
def sample_lag_model():
    return {
        "BNB": LagStats(
            symbol="BNB", lag_KS_median_days=1.5, lag_KS_p25_days=1.0,
            lag_SP_median_days=2.0, lag_SP_p25_days=1.0,
            cascade_validity_rate=0.68, event_count=12,
        ),
        "CAKE": LagStats(
            symbol="CAKE", lag_KS_median_days=2.0, lag_KS_p25_days=1.0,
            lag_SP_median_days=2.5, lag_SP_p25_days=1.5,
            cascade_validity_rate=0.61, event_count=8,
        ),
    }


@pytest.fixture
def sample_merged_df():
    """Panel with one BNB row where K_roc=3.5, S_roc=0.4, P_ret=0.01 (should fire signal)."""
    today = date(2026, 6, 20)
    return pd.DataFrame({
        "date": [pd.Timestamp(today), pd.Timestamp(today)],
        "symbol": ["BNB", "CAKE"],
        "K_roc": [3.5, 1.0],   # BNB above threshold, CAKE below
        "S_roc": [0.4, 0.3],
        "P_ret": [0.01, 0.005],
        "close": [580.0, 2.5],
        "open": [575.0, 2.4],
        "volume": [1e8, 5e6],
    })


class TestScanActiveSignals:
    def test_fires_signal_when_all_gates_pass(self, sample_merged_df, sample_lag_model):
        params = StrategyParameters(threshold_K=2.5, threshold_S=1.5, threshold_P_entry=0.03)
        active, suppressed = scan_active_signals(
            sample_merged_df, "2026-06-20", sample_lag_model, fg_value=55.0, params=params
        )
        assert len(active) >= 1
        bnb_signal = next((s for s in active if s.token == "BNB"), None)
        assert bnb_signal is not None
        assert bnb_signal.K_roc == pytest.approx(3.5, abs=0.01)

    def test_suppresses_when_fg_below_floor(self, sample_merged_df, sample_lag_model):
        params = StrategyParameters(threshold_K=2.5, fg_floor=25)
        active, suppressed = scan_active_signals(
            sample_merged_df, "2026-06-20", sample_lag_model, fg_value=20.0, params=params
        )
        assert len(active) == 0
        reasons = [s.reason for s in suppressed]
        assert "FG_below_floor" in reasons

    def test_suppresses_when_price_moved(self, sample_lag_model):
        """P_ret >= threshold_P_entry should suppress the signal."""
        df = pd.DataFrame({
            "date": [pd.Timestamp("2026-06-20")],
            "symbol": ["BNB"],
            "K_roc": [3.5],
            "S_roc": [0.3],
            "P_ret": [0.05],  # > 3% -> price already moved
            "close": [600.0],
            "open": [580.0],
            "volume": [1e8],
        })
        params = StrategyParameters()
        active, suppressed = scan_active_signals(df, "2026-06-20", sample_lag_model, 55.0, params)
        assert len(active) == 0
        assert any(s.reason == "price_already_moved" for s in suppressed)

    def test_suppresses_when_social_spiked(self, sample_lag_model):
        df = pd.DataFrame({
            "date": [pd.Timestamp("2026-06-20")],
            "symbol": ["BNB"],
            "K_roc": [3.5],
            "S_roc": [2.5],  # > threshold_S -> social already hot
            "P_ret": [0.01],
            "close": [580.0],
            "open": [575.0],
            "volume": [1e8],
        })
        params = StrategyParameters()
        active, suppressed = scan_active_signals(df, "2026-06-20", sample_lag_model, 55.0, params)
        assert len(active) == 0
        assert any(s.reason == "social_already_spiked" for s in suppressed)

    def test_high_kol_roc_gives_high_confidence(self, sample_lag_model):
        df = pd.DataFrame({
            "date": [pd.Timestamp("2026-06-20")],
            "symbol": ["BNB"],
            "K_roc": [15.0],  # > 5 * threshold_K(2.5) = 12.5 -> HIGH
            "S_roc": [0.1],
            "P_ret": [0.005],
            "close": [580.0],
            "open": [575.0],
            "volume": [1e8],
        })
        params = StrategyParameters(threshold_K=2.5)
        active, _ = scan_active_signals(df, "2026-06-20", sample_lag_model, 55.0, params)
        assert len(active) == 1
        assert active[0].confidence == "HIGH"

    def test_max_positions_cap(self, sample_lag_model):
        """With max_positions=1, only the strongest signal survives."""
        rows = []
        for i, sym in enumerate(["BNB", "CAKE"]):
            rows.append({
                "date": pd.Timestamp("2026-06-20"),
                "symbol": sym,
                "K_roc": 3.5 + i,
                "S_roc": 0.3,
                "P_ret": 0.01,
                "close": 100.0,
                "open": 99.0,
                "volume": 1e7,
            })
        df = pd.DataFrame(rows)
        params = StrategyParameters(max_positions=1)
        active, suppressed = scan_active_signals(df, "2026-06-20", sample_lag_model, 55.0, params)
        assert len(active) == 1
        assert any(s.reason == "max_positions_reached" for s in suppressed)

    def test_empty_df(self, sample_lag_model):
        df = pd.DataFrame(columns=["date", "symbol", "K_roc", "S_roc", "P_ret", "close", "open", "volume"])
        params = StrategyParameters()
        active, suppressed = scan_active_signals(df, "2026-06-20", sample_lag_model, 55.0, params)
        assert active == []
        assert suppressed == []


class TestBuildStrategySpec:
    def test_schema_valid(self, sample_lag_model, sample_merged_df):
        params = StrategyParameters()
        active, suppressed = scan_active_signals(
            sample_merged_df, "2026-06-20", sample_lag_model, 55.0, params
        )
        spec = build_strategy_spec(
            universe=["BNB", "CAKE"],
            lag_model=sample_lag_model,
            active_signals=active,
            suppressed_signals=suppressed,
            params=params,
        )
        assert isinstance(spec, StrategySpec)
        assert spec.skill == "pulselead"
        assert spec.version == "1.0.0"
        assert "BNB" in spec.universe

    def test_json_serializable(self, sample_lag_model):
        params = StrategyParameters()
        spec = build_strategy_spec(
            universe=["BNB"],
            lag_model=sample_lag_model,
            active_signals=[],
            suppressed_signals=[],
            params=params,
        )
        # Must be serializable to JSON without errors
        js = json.loads(spec.model_dump_json())
        assert js["skill"] == "pulselead"
        assert "per_token_lags" in js
        assert "BNB" in js["per_token_lags"]

    def test_per_token_lag_fields(self, sample_lag_model):
        spec = build_strategy_spec(["BNB"], sample_lag_model, [], [], None)
        bnb_lag = spec.per_token_lags.get("BNB")
        assert bnb_lag is not None
        assert bnb_lag.lag_KS_median_days == pytest.approx(1.5)
        assert bnb_lag.cascade_validity_rate == pytest.approx(0.68)
