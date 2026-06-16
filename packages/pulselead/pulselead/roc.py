"""
Rate-of-change engine for K (KOL), S (Social), P (Price) signals.
All computations are vectorized Pandas — no look-ahead bias.
"""
from __future__ import annotations

import pandas as pd


def compute_K_roc(kol_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily KOL mention rate-of-change per token.

    Input:  columns [date, symbol, kol_count]
    Output: adds column K_roc = (K[t] - K[t-1]) / max(K[t-1], 1)
    """
    if kol_df.empty:
        return kol_df.assign(K_roc=pd.Series(dtype=float))

    df = kol_df.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    df["kol_prev"] = df.groupby("symbol")["kol_count"].shift(1)
    df["K_roc"] = (df["kol_count"] - df["kol_prev"]) / df["kol_prev"].clip(lower=1)
    df["K_roc"] = df["K_roc"].fillna(0.0)
    return df.drop(columns=["kol_prev"])


def compute_S_roc(social_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily social mention rate-of-change per token.

    Input:  columns [date, symbol, social_count]
    Output: adds column S_roc = (S[t] - S[t-1]) / max(S[t-1], 1)
    """
    if social_df.empty:
        return social_df.assign(S_roc=pd.Series(dtype=float))

    df = social_df.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    df["social_prev"] = df.groupby("symbol")["social_count"].shift(1)
    df["S_roc"] = (df["social_count"] - df["social_prev"]) / df["social_prev"].clip(lower=1)
    df["S_roc"] = df["S_roc"].fillna(0.0)
    return df.drop(columns=["social_prev"])


def compute_P_ret(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily close-to-close return per token.

    Input:  columns [date, symbol, open, close, volume, ...]
    Output: adds column P_ret = (close[t] - close[t-1]) / close[t-1]
    """
    if ohlcv_df.empty:
        return ohlcv_df.assign(P_ret=pd.Series(dtype=float))

    df = ohlcv_df.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    df["close_prev"] = df.groupby("symbol")["close"].shift(1)
    df["P_ret"] = (df["close"] - df["close_prev"]) / df["close_prev"].clip(lower=1e-10)
    df["P_ret"] = df["P_ret"].fillna(0.0)
    return df.drop(columns=["close_prev"])


def merge_signals(
    kol_roc_df: pd.DataFrame,
    social_roc_df: pd.DataFrame,
    price_ret_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge K_roc, S_roc, P_ret into a single panel DataFrame aligned on [date, symbol].

    Returns columns: [date, symbol, open, close, volume, P_ret, K_roc, S_roc]
    """
    k_cols = ["date", "symbol", "K_roc"]
    s_cols = ["date", "symbol", "S_roc"]
    p_cols = ["date", "symbol", "P_ret", "close", "volume", "open"]

    k_sel = kol_roc_df[[c for c in k_cols if c in kol_roc_df.columns]]
    s_sel = social_roc_df[[c for c in s_cols if c in social_roc_df.columns]]
    p_sel = price_ret_df[[c for c in p_cols if c in price_ret_df.columns]]

    merged = p_sel.copy()
    if not k_sel.empty and "K_roc" in k_sel.columns:
        merged = merged.merge(k_sel, on=["date", "symbol"], how="left")
    if not s_sel.empty and "S_roc" in s_sel.columns:
        merged = merged.merge(s_sel, on=["date", "symbol"], how="left")

    for col in ["K_roc", "S_roc", "P_ret"]:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0)

    return merged.sort_values(["symbol", "date"]).reset_index(drop=True)
