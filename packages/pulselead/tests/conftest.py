"""
Shared pytest fixtures for PULSELEAD tests.
All fixtures use injected DataFrames — no real CMC calls.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest


def _make_dates(start: str = "2023-01-01", n: int = 120) -> list:
    s = date.fromisoformat(start)
    return [s + timedelta(days=i) for i in range(n)]


@pytest.fixture
def simple_ohlcv() -> pd.DataFrame:
    """Minimal OHLCV DataFrame for one token (BNB), 120 days."""
    dates = _make_dates(n=120)
    np.random.seed(42)
    prices = np.cumprod(1 + np.random.normal(0.002, 0.03, len(dates))) * 300
    return pd.DataFrame({
        "date": dates,
        "symbol": "BNB",
        "cmc_id": 1839,
        "open": prices * 0.99,
        "high": prices * 1.02,
        "low": prices * 0.97,
        "close": prices,
        "volume": np.random.uniform(1e8, 5e8, len(dates)),
    })


@pytest.fixture
def multi_token_ohlcv() -> pd.DataFrame:
    """OHLCV for BNB + CAKE, 180 days each."""
    dates = _make_dates(n=180)
    np.random.seed(7)
    rows = []
    for sym, base_price in [("BNB", 300.0), ("CAKE", 2.5)]:
        prices = np.cumprod(1 + np.random.normal(0.001, 0.025, len(dates))) * base_price
        for i, d in enumerate(dates):
            rows.append({
                "date": d,
                "symbol": sym,
                "cmc_id": 1839 if sym == "BNB" else 7186,
                "open": float(prices[i] * 0.99),
                "high": float(prices[i] * 1.02),
                "low": float(prices[i] * 0.98),
                "close": float(prices[i]),
                "volume": float(np.random.uniform(1e7, 2e8)),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def kol_series() -> pd.DataFrame:
    """Simple kol_count series for BNB with injected spikes."""
    dates = _make_dates(n=120)
    np.random.seed(11)
    counts = np.ones(len(dates)) * 2.0
    # Inject spikes at day 20, 50, 80
    counts[20] = 8.0
    counts[50] = 9.5
    counts[80] = 7.0
    return pd.DataFrame({
        "date": dates,
        "symbol": "BNB",
        "kol_count": counts,
    })


@pytest.fixture
def social_series() -> pd.DataFrame:
    """social_count series for BNB with matching response after kol spikes."""
    dates = _make_dates(n=120)
    counts = np.ones(len(dates)) * 1.5
    counts[22] = 5.0  # social spike 2d after KOL spike at 20
    counts[52] = 6.0  # social spike 2d after KOL spike at 50
    counts[82] = 4.5  # social spike 2d after KOL spike at 80
    return pd.DataFrame({
        "date": dates,
        "symbol": "BNB",
        "social_count": counts,
    })


@pytest.fixture
def price_series_with_lags(simple_ohlcv) -> pd.DataFrame:
    """OHLCV with deliberate price jumps 3d after KOL spikes."""
    df = simple_ohlcv.copy()
    # Inject price move at day 24, 54, 84 (KOL at 20/50/80, social at 22/52/82)
    for idx in [24, 54, 84]:
        if idx < len(df):
            df.loc[idx, "close"] = df.loc[idx - 1, "close"] * 1.08
    return df


@pytest.fixture
def merged_panel(kol_series, social_series, simple_ohlcv) -> pd.DataFrame:
    """Fully merged panel DataFrame with K_roc, S_roc, P_ret for BNB."""
    from pulselead.roc import compute_K_roc, compute_S_roc, compute_P_ret, merge_signals
    kol_roc = compute_K_roc(kol_series)
    social_roc = compute_S_roc(social_series)
    price_roc = compute_P_ret(simple_ohlcv)
    return merge_signals(kol_roc, social_roc, price_roc)


@pytest.fixture
def merged_with_events(kol_series, social_series, price_series_with_lags) -> pd.DataFrame:
    """Panel with injected KOL spikes, social responses, and price moves."""
    from pulselead.roc import compute_K_roc, compute_S_roc, compute_P_ret, merge_signals
    kol_roc = compute_K_roc(kol_series)
    social_roc = compute_S_roc(social_series)
    price_roc = compute_P_ret(price_series_with_lags)
    return merge_signals(kol_roc, social_roc, price_roc)
