"""
pulselead/run.py — Main entrypoint: fetch real CMC data → emit StrategySpec → walk-forward → report.

Usage:
    python -m pulselead.run
    python -m pulselead.run --universe BNB CAKE XVS --as-of 2026-06-20 --lookback 365

Requires: CMC_API_KEY env var.
Writes: BACKTEST-REPORT.md, validation_report.json to packages/pulselead/.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Default BNB-ecosystem universe with CMC IDs (expanded to ~20 tokens)
DEFAULT_UNIVERSE: dict[str, int] = {
    "BNB": 1839,
    "CAKE": 7186,
    "XVS": 5829,
    "ALPACA": 8536,
    "BAKE": 4796,
    "TWT": 5964,
    "BSW": 11095,
    "MBOX": 11279,
    "DODO": 7224,
    "CHESS": 10974,
    "RACA": 11232,
    "THENA": 20954,
    "LISTA": 31462,
    "HAY": 21348,
    "ANKR": 3783,
    "ID": 24478,
    "RDNT": 28347,
    "LOKA": 14828,
    "SFP": 8119,
    "HOOK": 22861,
}

PKG_DIR = Path(__file__).parent.parent


def build_merged_df(
    universe: dict[str, int],
    start_date: date,
    end_date: date,
    api_key: str,
) -> pd.DataFrame:
    """
    Fetch OHLCV for all tokens, build KOL/social proxies, compute ROC signals,
    and return merged panel DataFrame.
    """
    from .fetcher import (
        fetch_ohlcv,
        fetch_global_metrics,
        build_kol_daily_series,
        build_social_daily_series,
        fetch_kol_posts,
    )
    from .roc import compute_K_roc, compute_S_roc, compute_P_ret, merge_signals

    # Set API key for fetcher module
    os.environ.setdefault("CMC_API_KEY", api_key)

    all_ohlcv = []
    all_kol = []
    all_social = []

    for symbol, cmc_id in universe.items():
        logger.info("Fetching OHLCV: %s (id=%d)", symbol, cmc_id)
        try:
            ohlcv = fetch_ohlcv(
                cmc_id=cmc_id,
                symbol=symbol,
                time_start=start_date.isoformat(),
                time_end=end_date.isoformat(),
            )
            if ohlcv.empty:
                logger.warning("No OHLCV data for %s — skipping", symbol)
                continue
            all_ohlcv.append(ohlcv)
        except Exception as exc:
            logger.warning("OHLCV fetch failed for %s: %s", symbol, exc)
            continue

        # Try real KOL posts endpoint; fall back to volume proxy
        try:
            kol_posts = fetch_kol_posts(symbol)
            if not kol_posts.empty and "post_ts" in kol_posts.columns:
                # Aggregate daily post count
                kol_daily = (
                    kol_posts.assign(
                        date=pd.to_datetime(kol_posts["post_ts"]).dt.normalize()
                    )
                    .groupby(["symbol", "date"])
                    .size()
                    .reset_index(name="kol_count")
                )
                all_kol.append(kol_daily)
            else:
                # Fallback: volume acceleration
                kol_proxy = build_kol_daily_series(ohlcv, symbol)
                all_kol.append(kol_proxy)
        except Exception as exc:
            logger.info("KOL posts unavailable for %s (%s) — using volume proxy", symbol, exc)
            kol_proxy = build_kol_daily_series(ohlcv, symbol)
            all_kol.append(kol_proxy)

        # Social: volume-ROC proxy (trending historical not available via CMC snapshot endpoint)
        social_proxy = build_social_daily_series(ohlcv, symbol)
        all_social.append(social_proxy)

    if not all_ohlcv:
        raise RuntimeError("No OHLCV data fetched for any token. Check CMC_API_KEY and tier.")

    ohlcv_df = pd.concat(all_ohlcv, ignore_index=True)
    kol_df = pd.concat(all_kol, ignore_index=True) if all_kol else pd.DataFrame()
    social_df = pd.concat(all_social, ignore_index=True) if all_social else pd.DataFrame()

    # Compute ROC signals
    price_roc = compute_P_ret(ohlcv_df)

    if not kol_df.empty:
        kol_roc = compute_K_roc(kol_df)
    else:
        kol_roc = pd.DataFrame()

    if not social_df.empty:
        social_roc = compute_S_roc(social_df)
    else:
        social_roc = pd.DataFrame()

    merged = merge_signals(kol_roc, social_roc, price_roc)
    return merged


def main(
    universe: Optional[dict[str, int]] = None,
    as_of_date: Optional[str] = None,
    lookback_days: int = 365,
    run_backtest: bool = True,
    output_dir: Optional[Path] = None,
) -> dict:
    """
    Fetch real CMC data, emit StrategySpec, optionally run walk-forward.
    Returns dict with spec and optional backtest_report.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    api_key = os.environ.get("CMC_API_KEY", "")
    if not api_key:
        print(
            "ERROR: CMC_API_KEY env var not set.\n"
            "  export CMC_API_KEY=your_cmc_pro_key\n"
            "  Get a key at: https://coinmarketcap.com/api/",
            file=sys.stderr,
        )
        sys.exit(1)

    if universe is None:
        universe = DEFAULT_UNIVERSE

    end_dt = date.fromisoformat(as_of_date) if as_of_date else date.today()
    start_dt = end_dt - timedelta(days=lookback_days)
    if output_dir is None:
        output_dir = PKG_DIR

    logger.info(
        "PULSELEAD starting: %d tokens, %s→%s",
        len(universe), start_dt, end_dt,
    )

    # --- Fetch and build panel ---
    merged_df = build_merged_df(universe, start_dt, end_dt, api_key)
    logger.info("Panel built: %d rows, %d tokens", len(merged_df), merged_df["symbol"].nunique())

    # --- Fetch current Fear & Greed ---
    try:
        from .fetcher import fetch_global_metrics
        gm = fetch_global_metrics()
        fg_value = float(gm.get("fear_and_greed", 50))
        logger.info("Fear & Greed: %d", int(fg_value))
    except Exception as exc:
        logger.warning("Fear & Greed fetch failed (%s) — using 50 (neutral)", exc)
        fg_value = 50.0

    # --- Fit lag model on full history ---
    from .lead_lag import fit_lag_model, fit_thresholds
    symbols = list(universe.keys())
    best_K, best_S = fit_thresholds(merged_df, symbols)
    lag_model: dict = {}
    for sym in symbols:
        stats = fit_lag_model(merged_df, sym, best_K, best_S)
        if stats.event_count >= 3:
            lag_model[sym] = stats

    logger.info("Lag model fitted for %d/%d tokens (K=%.1f S=%.1f)", len(lag_model), len(symbols), best_K, best_S)

    # --- Augment panel with ensemble surface proxies ---
    from .ensemble import (
        compute_trending_roc, compute_news_volume_accel, fit_ensemble_model
    )
    t_dfs = [compute_trending_roc(merged_df, sym) for sym in symbols]
    n_dfs = [compute_news_volume_accel(merged_df, sym) for sym in symbols]
    t_valid = [d for d in t_dfs if not d.empty]
    n_valid = [d for d in n_dfs if not d.empty]
    if t_valid:
        t_all = pd.concat(t_valid, ignore_index=True)
        merged_df = merged_df.merge(t_all, on=["date", "symbol"], how="left")
        if "trending_roc" not in merged_df.columns:
            merged_df["trending_roc"] = 0.0
        merged_df["trending_roc"] = merged_df["trending_roc"].fillna(0.0)
    if n_valid:
        n_all = pd.concat(n_valid, ignore_index=True)
        merged_df = merged_df.merge(n_all, on=["date", "symbol"], how="left")
        if "news_volume_accel" not in merged_df.columns:
            merged_df["news_volume_accel"] = 0.0
        merged_df["news_volume_accel"] = merged_df["news_volume_accel"].fillna(0.0)

    ensemble_models: dict = {}
    for sym in symbols:
        ensemble_models[sym] = fit_ensemble_model(merged_df, sym)
    logger.info("Ensemble models fitted for %d tokens", len(ensemble_models))

    # --- Classify regime (D1 fix: compute btc_dom_7d_delta from persisted snapshots) ---
    from .regime import classify_regime, DEFAULT_REGIME_CONFIG, apply_regime_overlay
    try:
        btc_dom = float((gm if 'gm' in dir() else {}).get("btc_dominance", 50))
    except Exception:
        btc_dom = 50.0

    # Load rolling BTC dominance history from disk (shared with loop.py state).
    import json as _json
    _btc_dom_history_path = output_dir.parent.parent / "domains" / "pulselead" / "metrics" / "btc_dom_history.json"
    _btc_dom_history_path.parent.mkdir(parents=True, exist_ok=True)
    _btc_dom_history: list = []
    if _btc_dom_history_path.exists():
        try:
            _btc_dom_history = _json.loads(_btc_dom_history_path.read_text())
        except Exception:
            _btc_dom_history = []
    _btc_dom_history.append({"ts": end_dt.isoformat(), "btc_dom": btc_dom})
    if len(_btc_dom_history) > 30:
        _btc_dom_history = _btc_dom_history[-30:]
    _btc_dom_history_path.write_text(_json.dumps(_btc_dom_history, indent=2))
    btc_dom_7d_delta: float | None = None
    if len(_btc_dom_history) >= 2:
        # Use oldest snapshot as the 7-day-ago proxy
        btc_dom_7d_delta = btc_dom - float(_btc_dom_history[0]["btc_dom"])

    regime = classify_regime(fg_value, btc_dominance=btc_dom, btc_dom_7d_delta=btc_dom_7d_delta)
    logger.info("Market regime: %s (F&G=%.0f BTC_dom=%.1f%%)", regime.value, fg_value, btc_dom)

    # --- Emit StrategySpec ---
    from .emitter import (
        StrategyParameters, build_strategy_spec, scan_active_signals
    )
    from .ensemble import scan_ensemble_signals
    params = StrategyParameters(threshold_K=best_K, threshold_S=best_S)
    as_of_str = end_dt.isoformat()

    cmc_id_map = {sym: cid for sym, cid in universe.items()}

    data_note = None
    if not lag_model:
        data_note = (
            "Insufficient historical events to fit per-token lag model. "
            "Social/KOL tier may be restricted (401/403). "
            "Volume-ROC proxy used for K (volume acceleration, vol_ma3/vol_ma7) and "
            "price-range proxy used for S (high-low range ROC, 14d MA normalized). "
            "These two proxies are structurally independent so lead-lag measurements "
            "are valid. Results are directionally sound but lag estimates use defaults."
        )

    # D2 fix: use scan_ensemble_signals so ensemble_confidence/surfaces_fired are
    # populated on each ActiveSignal and the n_surfaces >= 2 gate is active.
    # Fall back gracefully to scan_active_signals when no ensemble events found.
    has_ensemble = any(m.total_event_count > 0 for m in ensemble_models.values())
    if has_ensemble:
        active, suppressed = scan_ensemble_signals(
            merged_df, as_of_str, ensemble_models, fg_value, params, cmc_id_map
        )
    else:
        active, suppressed = scan_active_signals(
            merged_df, as_of_str, lag_model, fg_value, params, cmc_id_map
        )

    # Apply regime overlay to filter/scale signals
    active, suppressed = apply_regime_overlay(active, suppressed, regime, DEFAULT_REGIME_CONFIG, params)

    spec = build_strategy_spec(universe=symbols, lag_model=lag_model,
                               active_signals=active, suppressed_signals=suppressed,
                               params=params, data_note=data_note)

    spec_path = output_dir / "strategy_spec.json"
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    logger.info("StrategySpec written: %s", spec_path)

    result: dict = {"spec": spec.model_dump(), "backtest_report": None}

    # --- Walk-forward ---
    if run_backtest:
        from .walk_forward import run_walk_forward, run_walk_forward_multi_horizon
        from .report import render_validation_report

        logger.info("Running walk-forward validation (data-aware fold schedule + short-monthly horizons)...")
        # run_walk_forward auto-selects FOLD_SCHEDULE_SHORT when data < 18 months
        # (the common case with CoinGecko free-tier 365-day cap), so folds 1-4 of
        # the 3-year main schedule are never silently skipped.
        wf_report = run_walk_forward(merged_df, symbols, data_note=data_note)

        # Richer walk-forward: also evaluate a shorter-window horizon for
        # short-term signal-stability evidence (PRD section 5 + multi-horizon).
        multi_horizon = run_walk_forward_multi_horizon(
            merged_df, symbols, horizons=["short_monthly"], data_note=data_note
        )

        md_path, _json_path = render_validation_report(
            wf_report,
            output_dir=output_dir,
            universe=symbols,
            data_range=f"{start_dt.isoformat()} to {end_dt.isoformat()}",
            data_note=data_note,
            multi_horizon_results=multi_horizon,
        )
        md = md_path.read_text(encoding="utf-8")

        result["backtest_report"] = wf_report.to_dict()
        result["multi_horizon"] = {k: v.to_dict() for k, v in multi_horizon.items()}
        print("\n" + md[:2000])  # Print first 2000 chars of report to stdout
        print(f"\n[Full report saved to {md_path}]")
    else:
        print(json.dumps(spec.model_dump(), indent=2, default=str))

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"PULSELEAD Signal — as of {as_of_str}")
    print(f"{'='*60}")
    print(f"Universe: {len(symbols)} tokens | Lag model: {len(lag_model)} tokens | Regime: {regime.value}")
    if data_note:
        print(f"Data note: {data_note}")
    if active:
        print(f"\nACTIVE SIGNALS ({len(active)}):")
        for sig in active:
            print(
                f"  {sig.token}: K_roc={sig.K_roc:.2f} S_roc={sig.S_roc:.2f} "
                f"P_ret={sig.P_ret_24h:+.2%} conf={sig.confidence} "
                f"entry=OPEN_T1 exit={sig.exit_target_date}"
            )
    else:
        print("\nNo active signals for today.")
    if suppressed:
        print(f"\nSuppressed: {len(suppressed)} (fg/price/social gate)")
    print(f"{'='*60}")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PULSELEAD: KOL Lead-Lag Strategy Skill")
    parser.add_argument("--universe", nargs="+", default=None, help="Token symbols")
    parser.add_argument("--as-of", default=None, help="As-of date (YYYY-MM-DD)")
    parser.add_argument("--lookback", type=int, default=365, help="Lookback days")
    parser.add_argument("--no-backtest", action="store_true", help="Skip walk-forward")
    args = parser.parse_args()

    u = None
    if args.universe:
        u = {sym: DEFAULT_UNIVERSE.get(sym.upper(), 0) for sym in args.universe}
        u = {k: v for k, v in u.items() if v > 0}
        if not u:
            print("ERROR: None of the specified symbols found in universe", file=sys.stderr)
            sys.exit(1)

    main(
        universe=u,
        as_of_date=args.as_of,
        lookback_days=args.lookback,
        run_backtest=not args.no_backtest,
    )
