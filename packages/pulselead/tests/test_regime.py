"""Tests for pulselead/regime.py — market regime classification and overlay."""
from __future__ import annotations

import pytest

from pulselead.emitter import ActiveSignal, StrategyParameters
from pulselead.regime import (
    DEFAULT_REGIME_CONFIG,
    MarketRegime,
    RegimeConfig,
    apply_regime_overlay,
    build_regime_series,
    classify_regime,
)


def _make_signal(token: str = "BNB", k_roc: float = 3.0, allocation: float = 0.05) -> ActiveSignal:
    return ActiveSignal(
        token=token,
        signal_date="2026-06-20",
        K_roc=k_roc,
        S_roc=0.3,
        P_ret_24h=0.01,
        lag_KS_estimate_days=1.5,
        lag_SP_estimate_days=2.0,
        allocation_pct=allocation,
        confidence="MEDIUM",
    )


class TestClassifyRegime:
    def test_extreme_fear_below_15(self):
        assert classify_regime(10.0) == MarketRegime.EXTREME_FEAR

    def test_extreme_fear_at_14(self):
        assert classify_regime(14.9) == MarketRegime.EXTREME_FEAR

    def test_bear_below_25(self):
        assert classify_regime(20.0) == MarketRegime.BEAR

    def test_bear_at_24(self):
        assert classify_regime(24.9) == MarketRegime.BEAR

    def test_neutral_range(self):
        assert classify_regime(40.0) == MarketRegime.NEUTRAL
        assert classify_regime(25.0) == MarketRegime.NEUTRAL
        assert classify_regime(54.9) == MarketRegime.NEUTRAL

    def test_bull_above_55(self):
        assert classify_regime(60.0) == MarketRegime.BULL
        assert classify_regime(55.0) == MarketRegime.BULL

    def test_btc_dominance_downgrade_bull_to_neutral(self):
        result = classify_regime(60.0, btc_dom_7d_delta=2.5)
        assert result == MarketRegime.NEUTRAL

    def test_btc_dominance_downgrade_neutral_to_bear(self):
        result = classify_regime(40.0, btc_dom_7d_delta=3.0)
        assert result == MarketRegime.BEAR

    def test_btc_dominance_no_downgrade_when_small_delta(self):
        result = classify_regime(60.0, btc_dom_7d_delta=1.5)
        assert result == MarketRegime.BULL

    def test_extreme_fear_cannot_downgrade_further(self):
        result = classify_regime(10.0, btc_dom_7d_delta=5.0)
        assert result == MarketRegime.EXTREME_FEAR


class TestApplyRegimeOverlay:
    def test_extreme_fear_blocks_all_signals(self):
        signals = [_make_signal("BNB"), _make_signal("CAKE")]
        params = StrategyParameters()
        active, suppressed = apply_regime_overlay(
            signals, [], MarketRegime.EXTREME_FEAR, DEFAULT_REGIME_CONFIG, params
        )
        assert len(active) == 0
        assert len(suppressed) == 2
        assert all("EXTREME_FEAR" in s.reason for s in suppressed)

    def test_bull_passes_all_signals(self):
        signals = [_make_signal("BNB"), _make_signal("CAKE")]
        params = StrategyParameters()
        active, suppressed = apply_regime_overlay(
            signals, [], MarketRegime.BULL, DEFAULT_REGIME_CONFIG, params
        )
        assert len(active) == 2

    def test_bear_reduces_positions(self):
        signals = [_make_signal(f"TOKEN{i}", k_roc=3.0 + i) for i in range(6)]
        params = StrategyParameters()
        active, suppressed = apply_regime_overlay(
            signals, [], MarketRegime.BEAR, DEFAULT_REGIME_CONFIG, params
        )
        max_pos = DEFAULT_REGIME_CONFIG.max_positions_scale["BEAR"]
        assert len(active) <= max_pos

    def test_allocation_scaled_in_bear(self):
        sig = _make_signal(allocation=0.05)
        params = StrategyParameters()
        active, _ = apply_regime_overlay(
            [sig], [], MarketRegime.BEAR, DEFAULT_REGIME_CONFIG, params
        )
        if active:
            expected = round(0.05 * DEFAULT_REGIME_CONFIG.allocation_scale["BEAR"], 4)
            assert active[0].allocation_pct == pytest.approx(expected, abs=0.001)

    def test_neutral_scales_allocation(self):
        sig = _make_signal(allocation=0.05)
        params = StrategyParameters()
        active, _ = apply_regime_overlay(
            [sig], [], MarketRegime.NEUTRAL, DEFAULT_REGIME_CONFIG, params
        )
        if active:
            expected = round(0.05 * DEFAULT_REGIME_CONFIG.allocation_scale["NEUTRAL"], 4)
            assert active[0].allocation_pct == pytest.approx(expected, abs=0.001)

    def test_suppressed_passthrough(self):
        from pulselead.emitter import SuppressedSignal
        sup = SuppressedSignal(token="XVS", reason="FG_below_floor", K_roc=3.0)
        _, suppressed = apply_regime_overlay([], [sup], MarketRegime.BULL, DEFAULT_REGIME_CONFIG, StrategyParameters())
        assert len(suppressed) == 1
        assert suppressed[0].token == "XVS"

    def test_empty_signals_noop(self):
        active, suppressed = apply_regime_overlay(
            [], [], MarketRegime.BEAR, DEFAULT_REGIME_CONFIG, StrategyParameters()
        )
        assert active == []
        assert suppressed == []


class TestBuildRegimeSeries:
    def test_produces_regime_per_date(self):
        fg_values = {
            "2024-01-01": 60.0,
            "2024-01-02": 30.0,
            "2024-01-03": 10.0,
        }
        result = build_regime_series(fg_values)
        assert result["2024-01-01"] == MarketRegime.BULL
        assert result["2024-01-02"] == MarketRegime.NEUTRAL
        assert result["2024-01-03"] == MarketRegime.EXTREME_FEAR

    def test_with_btc_dominance(self):
        fg_values = {f"2024-01-{i:02d}": 60.0 for i in range(1, 15)}
        btc_dom = {f"2024-01-{i:02d}": 40.0 + i * 0.5 for i in range(1, 15)}
        result = build_regime_series(fg_values, btc_dom)
        assert all(isinstance(v, MarketRegime) for v in result.values())
