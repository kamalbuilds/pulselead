"""
Live signal API server for PULSELEAD.

Endpoints:
  GET /health            — liveness check
  GET /spec              — current StrategySpec (cached 10 min)
  GET /signal            — active lead-lag signals on real CMC data
  GET /regime            — current market regime (F&G + BTC dom)
  GET /ensemble/{token}  — per-token ensemble surface breakdown

Usage: python -m pulselead.serve
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False
    FastAPI = None  # type: ignore

CACHE_TTL_SECONDS = 600  # 10 minutes

_cache: Dict[str, Any] = {
    "spec": None,
    "computed_at": None,
    "regime": None,
    "ensemble": {},
    "global_metrics": None,
}

# D2 fix: rolling BTC dominance history for the server's live regime classification.
# Without this, btc_dom_7d_delta is always None and the BEAR downgrade branch is dead
# in both /signal and /regime endpoints.
_btc_dom_history: list = []


def _get_api_key() -> Optional[str]:
    return os.environ.get("CMC_API_KEY", "") or None


def _cache_age_s() -> float:
    if _cache["computed_at"] is None:
        return float("inf")
    return time.time() - _cache["computed_at"]


def _refresh_spec() -> Dict[str, Any]:
    """Fetch fresh signals from CMC using the 5-token fast universe."""
    from .run import DEFAULT_UNIVERSE, build_merged_df, PKG_DIR
    from .fetcher import fetch_global_metrics
    from .lead_lag import fit_lag_model, fit_thresholds
    from .emitter import StrategyParameters, build_strategy_spec, scan_active_signals
    from .ensemble import fit_ensemble_model, scan_ensemble_signals, compute_trending_roc, compute_news_volume_accel
    from .regime import classify_regime, DEFAULT_REGIME_CONFIG, apply_regime_overlay
    from .roc import merge_signals
    import pandas as pd
    from datetime import date

    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError("CMC_API_KEY is not set")

    # Small 5-token universe for speed (server refresh)
    fast_tokens = dict(list(DEFAULT_UNIVERSE.items())[:5])
    today = date.today()
    start = today.__class__.fromisoformat(str(today))
    from datetime import timedelta
    start_dt = today - timedelta(days=90)

    merged_df = build_merged_df(fast_tokens, start_dt, today, api_key)

    gm = fetch_global_metrics()
    fg_value = float(gm.get("fear_and_greed", 50))
    btc_dom = float(gm.get("btc_dominance", 50))
    _cache["global_metrics"] = gm

    # D2 fix: maintain rolling BTC dominance history to compute btc_dom_7d_delta
    # so the BEAR downgrade branch in classify_regime fires in /signal and /regime.
    global _btc_dom_history
    _btc_dom_history.append({"ts": datetime.now(timezone.utc).isoformat(), "btc_dom": btc_dom})
    if len(_btc_dom_history) > 14:
        _btc_dom_history = _btc_dom_history[-14:]
    btc_dom_7d_delta: Optional[float] = None
    if len(_btc_dom_history) >= 2:
        btc_dom_7d_delta = btc_dom - float(_btc_dom_history[0]["btc_dom"])

    symbols = list(fast_tokens.keys())
    best_K, best_S = fit_thresholds(merged_df, symbols)
    lag_model: dict = {}
    for sym in symbols:
        stats = fit_lag_model(merged_df, sym, best_K, best_S)
        if stats.event_count >= 2:
            lag_model[sym] = stats

    # Augment merged_df with trending and news proxies for ensemble
    from .fetcher import build_kol_daily_series
    trending_dfs = []
    news_dfs = []
    for sym in symbols:
        t_df = compute_trending_roc(merged_df, sym)
        n_df = compute_news_volume_accel(merged_df, sym)
        trending_dfs.append(t_df)
        news_dfs.append(n_df)

    _trending_nonempty = [d for d in trending_dfs if not d.empty]
    if _trending_nonempty:
        t_all = pd.concat(_trending_nonempty, ignore_index=True)
        if not t_all.empty:
            merged_df = merged_df.merge(t_all, on=["date", "symbol"], how="left")
            merged_df["trending_roc"] = merged_df.get("trending_roc", pd.Series(0.0, index=merged_df.index)).fillna(0.0)
    if "trending_roc" not in merged_df.columns:
        merged_df["trending_roc"] = 0.0

    _news_nonempty = [d for d in news_dfs if not d.empty]
    if _news_nonempty:
        n_all = pd.concat(_news_nonempty, ignore_index=True)
        if not n_all.empty:
            merged_df = merged_df.merge(n_all, on=["date", "symbol"], how="left")
            merged_df["news_volume_accel"] = merged_df.get("news_volume_accel", pd.Series(0.0, index=merged_df.index)).fillna(0.0)
    if "news_volume_accel" not in merged_df.columns:
        merged_df["news_volume_accel"] = 0.0

    # Fit ensemble models
    ensemble_models: dict = {}
    for sym in symbols:
        em = fit_ensemble_model(merged_df, sym)
        ensemble_models[sym] = em
        _cache["ensemble"][sym] = em.to_dict()

    params = StrategyParameters(threshold_K=best_K, threshold_S=best_S)
    as_of_str = today.isoformat()
    cmc_id_map = {sym: cid for sym, cid in fast_tokens.items()}

    active, suppressed_list = scan_active_signals(
        merged_df, as_of_str, lag_model, fg_value, params, cmc_id_map
    )

    # Apply regime overlay (D2 fix: pass btc_dom_7d_delta so BEAR downgrade branch fires)
    regime = classify_regime(fg_value, btc_dominance=btc_dom, btc_dom_7d_delta=btc_dom_7d_delta)
    _cache["regime"] = {
        "regime": regime.value,
        "fg_value": fg_value,
        "btc_dominance": btc_dom,
        "btc_dom_7d_delta": btc_dom_7d_delta,
    }
    active, suppressed_list = apply_regime_overlay(active, suppressed_list, regime, DEFAULT_REGIME_CONFIG, params)

    spec = build_strategy_spec(
        universe=symbols,
        lag_model=lag_model,
        active_signals=active,
        suppressed_signals=suppressed_list,
        params=params,
    )

    return spec.model_dump()


if _FASTAPI_AVAILABLE:
    app = FastAPI(
        title="PULSELEAD Signal API",
        description="Live KOL lead-lag signals with ensemble surface fusion and regime overlay",
        version="1.0.0",
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        api_key_present = bool(_get_api_key())
        return {
            "status": "ok",
            "version": "1.0.0",
            "cache_age_s": round(_cache_age_s(), 1),
            "cache_valid": _cache_age_s() < CACHE_TTL_SECONDS,
            "api_key_configured": api_key_present,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/spec")
    def get_spec() -> Any:
        if not _get_api_key():
            raise HTTPException(status_code=503, detail="CMC_API_KEY not configured")
        if _cache["spec"] is None or _cache_age_s() > CACHE_TTL_SECONDS:
            try:
                _cache["spec"] = _refresh_spec()
                _cache["computed_at"] = time.time()
            except Exception as exc:
                logger.error("Spec refresh failed: %s", exc)
                if _cache["spec"] is None:
                    raise HTTPException(status_code=503, detail=f"Signal fetch failed: {exc}")
        return JSONResponse(content=_cache["spec"])

    @app.get("/signal")
    def get_signal() -> Any:
        if not _get_api_key():
            raise HTTPException(status_code=503, detail="CMC_API_KEY not configured")
        if _cache["spec"] is None or _cache_age_s() > CACHE_TTL_SECONDS:
            try:
                _cache["spec"] = _refresh_spec()
                _cache["computed_at"] = time.time()
            except Exception as exc:
                logger.error("Signal refresh failed: %s", exc)
                if _cache["spec"] is None:
                    raise HTTPException(status_code=503, detail=f"Signal fetch failed: {exc}")
        spec = _cache["spec"]
        regime_info = _cache.get("regime", {}) or {}
        return JSONResponse(content={
            "as_of_date": spec.get("generated_at", ""),
            "active_signals": spec.get("active_signals", []),
            "suppressed_signals": spec.get("suppressed_signals", []),
            "regime": regime_info.get("regime", "NEUTRAL"),
            "fg_value": regime_info.get("fg_value", 50),
            "cache_age_s": round(_cache_age_s(), 1),
        })

    @app.get("/regime")
    def get_regime() -> Any:
        if not _get_api_key():
            raise HTTPException(status_code=503, detail="CMC_API_KEY not configured")
        # Return cached regime if available and fresh
        if _cache["regime"] is not None and _cache["global_metrics"] is not None and _cache_age_s() <= CACHE_TTL_SECONDS:
            regime_info = _cache["regime"]
            return JSONResponse(content={
                "regime": regime_info.get("regime", "NEUTRAL"),
                "fg_value": regime_info.get("fg_value", 50),
                "btc_dominance": regime_info.get("btc_dominance", 50),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
        # Fetch fresh global metrics
        try:
            from .fetcher import fetch_global_metrics
            from .regime import classify_regime
            gm = fetch_global_metrics()
            fg = float(gm.get("fear_and_greed", 50))
            btc_dom = float(gm.get("btc_dominance", 50))
            # D2 fix: update rolling btc_dom_history so delta is computed correctly here too
            global _btc_dom_history
            _btc_dom_history.append({"ts": datetime.now(timezone.utc).isoformat(), "btc_dom": btc_dom})
            if len(_btc_dom_history) > 14:
                _btc_dom_history = _btc_dom_history[-14:]
            _btc_dom_7d_delta: Optional[float] = None
            if len(_btc_dom_history) >= 2:
                _btc_dom_7d_delta = btc_dom - float(_btc_dom_history[0]["btc_dom"])
            regime = classify_regime(fg, btc_dominance=btc_dom, btc_dom_7d_delta=_btc_dom_7d_delta)
            _cache["global_metrics"] = gm
            _cache["regime"] = {
                "regime": regime.value,
                "fg_value": fg,
                "btc_dominance": btc_dom,
                "btc_dom_7d_delta": _btc_dom_7d_delta,
            }
            if _cache["computed_at"] is None:
                _cache["computed_at"] = time.time()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Global metrics fetch failed: {exc}")

        regime_info = _cache["regime"]
        return JSONResponse(content={
            "regime": regime_info.get("regime", "NEUTRAL"),
            "fg_value": regime_info.get("fg_value", 50),
            "btc_dominance": regime_info.get("btc_dominance", 50),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    @app.get("/ensemble/{token}")
    def get_ensemble(token: str) -> Any:
        token_upper = token.upper()
        ensemble_data = _cache.get("ensemble", {})
        if token_upper not in ensemble_data:
            if not _get_api_key():
                raise HTTPException(status_code=503, detail="CMC_API_KEY not configured")
            raise HTTPException(
                status_code=404,
                detail=f"No ensemble data for {token_upper}. Call /spec first to populate cache.",
            )
        return JSONResponse(content=ensemble_data[token_upper])

else:
    # Stub app for environments without FastAPI — raises ImportError at instantiation
    class app:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("fastapi is required: pip install fastapi uvicorn")
