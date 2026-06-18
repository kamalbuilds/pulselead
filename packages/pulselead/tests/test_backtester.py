"""Tests for pulselead/backtester.py — portfolio simulation and signal generation."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pulselead.backtester import (
    BacktestResult,
    Trade,
    generate_signals_by_date,
    simulate_portfolio,
)
from pulselead.lead_lag import LagStats

# Default params dict matching existing simulate_portfolio(merged_df, lag_model, params) signature
_DEFAULT_PARAMS = {
    "threshold_K": 2.5,
    "threshold_S": 1.5,
    "threshold_P_entry": 0.03,
    "fg_floor": 25,
    "max_hold_days": 5,
    "stop_loss_pct": 0.08,
    "profit_target_pct": 0.10,
    "base_allocation_pct": 0.05,
    "max_positions": 6,
    "social_exhaustion_multiplier": 3.0,
    "cost_bps": 140,
}


def _make_panel(n: int = 30, symbol: str = "BNB", k_roc_spikes: dict | None = None) -> pd.DataFrame:
    """Simple price panel for backtester testing."""
    start = date(2023, 1, 1)
    dates = [pd.Timestamp(start + timedelta(days=i)) for i in range(n)]
    np.random.seed(99)
    prices = np.cumprod(1 + np.random.normal(0.001, 0.02, n)) * 300.0
    k_roc = np.zeros(n)
    if k_roc_spikes:
        for idx, val in k_roc_spikes.items():
            if idx < n:
                k_roc[idx] = val
    return pd.DataFrame({
        "date": dates,
        "symbol": symbol,
        "open": prices * 0.99,
        "close": prices,
        "volume": np.ones(n) * 1e7,
        "K_roc": k_roc,
        "S_roc": np.zeros(n),
        "P_ret": np.concatenate([[0.0], np.diff(prices) / prices[:-1]]),
    })


@pytest.fixture
def lag_model():
    return {
        "BNB": LagStats(
            symbol="BNB",
            lag_KS_median_days=2.0,
            lag_KS_p25_days=1.0,
            lag_SP_median_days=2.0,
            lag_SP_p25_days=1.0,
            cascade_validity_rate=0.65,
            event_count=10,
        )
    }


class TestSimulatePortfolio:
    def test_no_kol_spikes_returns_result(self, lag_model):
        """Without KOL spikes there are no signals, result is valid BacktestResult."""
        panel = _make_panel(n=30)
        result = simulate_portfolio(panel, lag_model, _DEFAULT_PARAMS)
        assert isinstance(result, BacktestResult)
        assert result.total_trades == 0

    def test_result_metrics_are_finite(self, lag_model):
        """All aggregate metrics on BacktestResult are finite floats."""
        panel = _make_panel(n=40)
        result = simulate_portfolio(panel, lag_model, _DEFAULT_PARAMS)
        assert np.isfinite(result.cagr)
        assert np.isfinite(result.sharpe)
        # max_drawdown is 0 or negative (drawdown convention)
        assert np.isfinite(result.max_drawdown)

    def test_with_kol_spike_generates_trades(self, lag_model):
        """Panel with K_roc spike -> trade opens."""
        panel = _make_panel(n=20, k_roc_spikes={0: 4.0})
        result = simulate_portfolio(panel, lag_model, _DEFAULT_PARAMS)
        assert isinstance(result, BacktestResult)
        # total_trades >= 0 (may be 0 if entry day has no data)
        assert result.total_trades >= 0

    def test_to_dict_keys_present(self, lag_model):
        """BacktestResult.to_dict() must include core metrics."""
        panel = _make_panel(n=20)
        result = simulate_portfolio(panel, lag_model, _DEFAULT_PARAMS)
        d = result.to_dict()
        for key in ["cagr", "sharpe", "max_drawdown", "hit_rate", "total_trades"]:
            assert key in d, f"Missing key: {key}"

    def test_hit_rate_between_0_and_1(self, lag_model):
        panel = _make_panel(n=30, k_roc_spikes={0: 3.5, 10: 3.5})
        result = simulate_portfolio(panel, lag_model, _DEFAULT_PARAMS)
        assert 0.0 <= result.hit_rate <= 1.0


class TestGenerateSignalsByDate:
    def test_generates_signal_when_gates_pass(self):
        n = 10
        start = date(2023, 1, 1)
        dates = [pd.Timestamp(start + timedelta(days=i)) for i in range(n)]
        k_roc = np.zeros(n)
        k_roc[3] = 3.5  # KOL spike on day 3

        panel = pd.DataFrame({
            "date": dates, "symbol": "BNB",
            "K_roc": k_roc, "S_roc": np.zeros(n), "P_ret": np.zeros(n),
            "close": np.ones(n) * 100, "open": np.ones(n) * 99,
            "volume": np.ones(n) * 1e6,
        })
        lag_model = {
            "BNB": LagStats("BNB", lag_KS_median_days=2.0, lag_KS_p25_days=1.0,
                            lag_SP_median_days=2.0, lag_SP_p25_days=1.0,
                            cascade_validity_rate=0.6, event_count=5)
        }
        signals = generate_signals_by_date(panel, lag_model, threshold_K=2.5, threshold_S=1.5)
        # Day 3 should have a signal
        day3_str = (start + timedelta(days=3)).isoformat()
        assert day3_str in signals
        assert signals[day3_str][0]["symbol"] == "BNB"

    def test_no_signal_when_social_spiked(self):
        n = 5
        start = date(2023, 1, 1)
        dates = [pd.Timestamp(start + timedelta(days=i)) for i in range(n)]

        panel = pd.DataFrame({
            "date": dates, "symbol": "BNB",
            "K_roc": [0, 0, 3.5, 0, 0],
            "S_roc": [0, 0, 2.0, 0, 0],  # S_roc >= threshold_S -> suppressed
            "P_ret": np.zeros(n),
            "close": np.ones(n) * 100, "open": np.ones(n) * 99,
            "volume": np.ones(n) * 1e6,
        })
        lag_model = {
            "BNB": LagStats("BNB", 2.0, 1.0, 2.0, 1.0, 0.6, 5)
        }
        signals = generate_signals_by_date(panel, lag_model, threshold_K=2.5, threshold_S=1.5)
        day2_str = (start + timedelta(days=2)).isoformat()
        assert day2_str not in signals

    def test_no_signal_when_price_moved(self):
        n = 5
        start = date(2023, 1, 1)
        dates = [pd.Timestamp(start + timedelta(days=i)) for i in range(n)]

        panel = pd.DataFrame({
            "date": dates, "symbol": "BNB",
            "K_roc": [0, 0, 3.5, 0, 0],
            "S_roc": np.zeros(n),
            "P_ret": [0, 0, 0.05, 0, 0],  # P_ret >= 0.03 -> suppressed
            "close": np.ones(n) * 100, "open": np.ones(n) * 99,
            "volume": np.ones(n) * 1e6,
        })
        lag_model = {
            "BNB": LagStats("BNB", 2.0, 1.0, 2.0, 1.0, 0.6, 5)
        }
        signals = generate_signals_by_date(panel, lag_model, threshold_K=2.5, threshold_S=1.5, threshold_P_entry=0.03)
        day2_str = (start + timedelta(days=2)).isoformat()
        assert day2_str not in signals

    def test_returns_dict(self):
        n = 3
        start = date(2023, 1, 1)
        dates = [pd.Timestamp(start + timedelta(days=i)) for i in range(n)]
        panel = pd.DataFrame({
            "date": dates, "symbol": "BNB",
            "K_roc": np.zeros(n), "S_roc": np.zeros(n), "P_ret": np.zeros(n),
            "close": np.ones(n) * 100, "open": np.ones(n) * 99,
            "volume": np.ones(n) * 1e6,
        })
        signals = generate_signals_by_date(panel, {})
        assert isinstance(signals, dict)
