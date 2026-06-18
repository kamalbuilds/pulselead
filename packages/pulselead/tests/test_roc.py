"""Tests for pulselead/roc.py — ROC computation functions."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pulselead.roc import compute_K_roc, compute_P_ret, compute_S_roc, merge_signals


def _kol_df(counts: list, symbol: str = "BNB") -> pd.DataFrame:
    start = date(2023, 1, 1)
    return pd.DataFrame({
        "date": [start + timedelta(days=i) for i in range(len(counts))],
        "symbol": symbol,
        "kol_count": counts,
    })


def _social_df(counts: list, symbol: str = "BNB") -> pd.DataFrame:
    start = date(2023, 1, 1)
    return pd.DataFrame({
        "date": [start + timedelta(days=i) for i in range(len(counts))],
        "symbol": symbol,
        "social_count": counts,
    })


def _ohlcv_df(closes: list, symbol: str = "BNB") -> pd.DataFrame:
    start = date(2023, 1, 1)
    return pd.DataFrame({
        "date": [start + timedelta(days=i) for i in range(len(closes))],
        "symbol": symbol,
        "open": closes,
        "close": closes,
        "volume": [1e6] * len(closes),
    })


class TestComputeKRoc:
    def test_basic_roc(self):
        df = _kol_df([2.0, 4.0, 8.0])
        result = compute_K_roc(df)
        assert "K_roc" in result.columns
        # Day 0: no prior -> 0; Day 1: (4-2)/2=1.0; Day 2: (8-4)/4=1.0
        assert result["K_roc"].iloc[0] == pytest.approx(0.0)
        assert result["K_roc"].iloc[1] == pytest.approx(1.0)
        assert result["K_roc"].iloc[2] == pytest.approx(1.0)

    def test_zero_division_guard(self):
        """K_roc when prior kol_count is 0 should not raise ZeroDivisionError."""
        df = _kol_df([0.0, 5.0])
        result = compute_K_roc(df)
        assert np.isfinite(result["K_roc"].iloc[1])

    def test_empty_df(self):
        df = pd.DataFrame(columns=["date", "symbol", "kol_count"])
        result = compute_K_roc(df)
        assert "K_roc" in result.columns
        assert len(result) == 0

    def test_multi_symbol_independent(self):
        """K_roc should not bleed across symbols."""
        df1 = _kol_df([1.0, 5.0], "BNB")
        df2 = _kol_df([1.0, 2.0], "CAKE")
        combined = pd.concat([df1, df2], ignore_index=True)
        result = compute_K_roc(combined)
        bnb = result[result["symbol"] == "BNB"]["K_roc"].tolist()
        cake = result[result["symbol"] == "CAKE"]["K_roc"].tolist()
        # BNB: 0, 4.0; CAKE: 0, 1.0
        assert bnb[1] == pytest.approx(4.0)
        assert cake[1] == pytest.approx(1.0)

    def test_no_nan_in_output(self):
        df = _kol_df([3.0, 3.0, 6.0, 3.0, 9.0])
        result = compute_K_roc(df)
        assert not result["K_roc"].isna().any()


class TestComputeSRoc:
    def test_basic_roc(self):
        df = _social_df([1.0, 3.0])
        result = compute_S_roc(df)
        assert "S_roc" in result.columns
        assert result["S_roc"].iloc[1] == pytest.approx(2.0)

    def test_empty_returns_column(self):
        df = pd.DataFrame(columns=["date", "symbol", "social_count"])
        result = compute_S_roc(df)
        assert "S_roc" in result.columns


class TestComputePRet:
    def test_basic_return(self):
        df = _ohlcv_df([100.0, 110.0])
        result = compute_P_ret(df)
        assert "P_ret" in result.columns
        assert result["P_ret"].iloc[1] == pytest.approx(0.1)

    def test_negative_return(self):
        df = _ohlcv_df([100.0, 90.0])
        result = compute_P_ret(df)
        assert result["P_ret"].iloc[1] == pytest.approx(-0.1)

    def test_no_nan(self):
        df = _ohlcv_df([50.0, 52.0, 48.0, 55.0])
        result = compute_P_ret(df)
        assert not result["P_ret"].isna().any()


class TestMergeSignals:
    def test_merge_preserves_all_rows(self):
        kol = compute_K_roc(_kol_df([1.0, 2.0, 3.0]))
        social = compute_S_roc(_social_df([1.0, 2.0, 3.0]))
        price = compute_P_ret(_ohlcv_df([100.0, 105.0, 103.0]))
        merged = merge_signals(kol, social, price)
        assert len(merged) == 3
        assert set(["date", "symbol", "K_roc", "S_roc", "P_ret"]).issubset(merged.columns)

    def test_merge_fills_missing_with_zero(self):
        """If K or S columns are missing, they should be filled with 0."""
        kol = pd.DataFrame()
        social = pd.DataFrame()
        price = compute_P_ret(_ohlcv_df([100.0, 110.0]))
        merged = merge_signals(kol, social, price)
        assert (merged["K_roc"] == 0.0).all()
        assert (merged["S_roc"] == 0.0).all()
