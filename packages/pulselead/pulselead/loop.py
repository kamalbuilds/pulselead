"""
Signal refresh loop for PULSELEAD.
Fetches live CMC signals, applies ensemble + regime overlay, writes updated spec,
and logs to domains/pulselead/metrics/loop.jsonl.

Usage: python -m pulselead.loop [--interval 3600] [--max-runs N]

Tries to import shared.loop first; falls back to stdlib threading.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

try:
    from shared.loop import run_loop as _shared_run_loop, LoopConfig, CycleResult
    SHARED_LOOP = True
except ImportError:
    SHARED_LOOP = False

DOMAIN = "pulselead"
PKG_DIR = Path(__file__).parent.parent
REPO_ROOT = PKG_DIR.parent.parent
METRICS_DIR = REPO_ROOT / "domains" / DOMAIN / "metrics"
DOMAIN_README = REPO_ROOT / "domains" / DOMAIN / "README.md"


def _ensure_dirs() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)


def _log_cycle(entry: dict) -> None:
    _ensure_dirs()
    log_path = METRICS_DIR / "loop.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def _save_state(state: dict) -> None:
    _ensure_dirs()
    state_path = METRICS_DIR / "loop_state.json"
    state_path.write_text(json.dumps(state, default=str, indent=2), encoding="utf-8")


def _load_state() -> dict:
    _ensure_dirs()
    state_path = METRICS_DIR / "loop_state.json"
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"run_count": 0, "last_run": None, "last_status": None}


def _append_timeline(line: str) -> None:
    if not DOMAIN_README.exists():
        return
    content = DOMAIN_README.read_text(encoding="utf-8")
    if "## Timeline" in content:
        content += f"\n{line}"
    else:
        content += f"\n\n## Timeline\n{line}"
    DOMAIN_README.write_text(content, encoding="utf-8")


def run_cycle(state: dict) -> dict:
    """
    One loop cycle:
    1. Fetch global metrics (F&G + BTC dom)
    2. Classify regime
    3. Load cached OHLCV or fetch small universe
    4. Compute signals for today
    5. Apply ensemble + regime overlay
    6. Write updated strategy_spec.json
    7. Return cycle result
    """
    from .fetcher import fetch_global_metrics
    from .regime import classify_regime, DEFAULT_REGIME_CONFIG, apply_regime_overlay
    from .run import DEFAULT_UNIVERSE, build_merged_df, PKG_DIR as _PKG_DIR
    from .lead_lag import fit_lag_model, fit_thresholds
    from .emitter import StrategyParameters, build_strategy_spec, scan_active_signals
    from .ensemble import fit_ensemble_model, scan_ensemble_signals, compute_trending_roc, compute_news_volume_accel
    import pandas as pd
    from datetime import date, timedelta

    api_key = os.environ.get("CMC_API_KEY", "")
    if not api_key:
        return {
            "ok": False,
            "error": "CMC_API_KEY not set",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    try:
        gm = fetch_global_metrics()
        fg_value = float(gm.get("fear_and_greed", 50))
        btc_dom = float(gm.get("btc_dominance", 50))
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Global metrics fetch failed: {exc}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # D1 fix: compute btc_dom_7d_delta from rolling BTC dominance snapshots
    # stored in loop_state.json so the BEAR downgrade branch fires correctly.
    btc_dom_history: list = state.get("btc_dom_history", [])
    btc_dom_history.append({"ts": datetime.now(timezone.utc).isoformat(), "btc_dom": btc_dom})
    # Keep only last 14 readings (covers ~7-day delta even at 12h refresh)
    if len(btc_dom_history) > 14:
        btc_dom_history = btc_dom_history[-14:]
    state["btc_dom_history"] = btc_dom_history

    btc_dom_7d_delta: float | None = None
    if len(btc_dom_history) >= 2:
        oldest = btc_dom_history[0]["btc_dom"]
        btc_dom_7d_delta = btc_dom - float(oldest)

    regime = classify_regime(fg_value, btc_dominance=btc_dom, btc_dom_7d_delta=btc_dom_7d_delta)

    # Use small fast universe (5 tokens) for the loop cycle
    fast_universe = dict(list(DEFAULT_UNIVERSE.items())[:5])
    today = date.today()
    start_dt = today - timedelta(days=90)

    try:
        merged_df = build_merged_df(fast_universe, start_dt, today, api_key)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Data fetch failed: {exc}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "regime": regime.value,
            "fg_value": fg_value,
        }

    symbols = list(fast_universe.keys())
    best_K, best_S = fit_thresholds(merged_df, symbols)

    lag_model: dict = {}
    for sym in symbols:
        stats = fit_lag_model(merged_df, sym, best_K, best_S)
        if stats.event_count >= 2:
            lag_model[sym] = stats

    # Augment with ensemble surface proxies
    t_dfs = [compute_trending_roc(merged_df, sym) for sym in symbols]
    n_dfs = [compute_news_volume_accel(merged_df, sym) for sym in symbols]

    t_valid = [d for d in t_dfs if not d.empty]
    n_valid = [d for d in n_dfs if not d.empty]

    if t_valid:
        t_all = pd.concat(t_valid, ignore_index=True)
        merged_df = merged_df.merge(t_all, on=["date", "symbol"], how="left")
        merged_df["trending_roc"] = merged_df.get("trending_roc", pd.Series(0.0, index=merged_df.index)).fillna(0.0)

    if n_valid:
        n_all = pd.concat(n_valid, ignore_index=True)
        merged_df = merged_df.merge(n_all, on=["date", "symbol"], how="left")
        merged_df["news_volume_accel"] = merged_df.get("news_volume_accel", pd.Series(0.0, index=merged_df.index)).fillna(0.0)

    ensemble_models: dict = {}
    for sym in symbols:
        ensemble_models[sym] = fit_ensemble_model(merged_df, sym)

    params = StrategyParameters(threshold_K=best_K, threshold_S=best_S)
    as_of_str = today.isoformat()
    cmc_id_map = {sym: cid for sym, cid in fast_universe.items()}

    # D2 fix: use scan_ensemble_signals (n_surfaces >= 2 gate) instead of
    # scan_active_signals so ensemble_confidence and surfaces_fired are populated.
    # Fall back to scan_active_signals if ensemble models are all empty (no events).
    from .ensemble import scan_ensemble_signals
    has_ensemble = any(m.total_event_count > 0 for m in ensemble_models.values())
    if has_ensemble:
        active, suppressed = scan_ensemble_signals(
            merged_df, as_of_str, ensemble_models, fg_value, params, cmc_id_map
        )
    else:
        active, suppressed = scan_active_signals(
            merged_df, as_of_str, lag_model, fg_value, params, cmc_id_map
        )
    active, suppressed = apply_regime_overlay(active, suppressed, regime, DEFAULT_REGIME_CONFIG, params)

    spec = build_strategy_spec(
        universe=symbols,
        lag_model=lag_model,
        active_signals=active,
        suppressed_signals=suppressed,
        params=params,
    )

    spec_path = _PKG_DIR / "strategy_spec.json"
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    # F6: UTC-day round-trip enforcement tracker.
    # Track whether a BUY and SELL have been completed today. At 23:00 UTC if no
    # round-trip was done, a forced minimum-size trade is flagged so the live
    # execution layer (if hooked) can ensure daily scoring compliance.
    now_utc = datetime.now(timezone.utc)
    utc_day = now_utc.strftime("%Y-%m-%d")
    day_state: dict = state.get("utc_day_state", {})
    if day_state.get("date") != utc_day:
        # Reset on new UTC day
        day_state = {"date": utc_day, "has_round_trip": False, "trade_count": 0}
    if active:
        # Mark that we have signals today; actual round-trip tracking happens in
        # the execution layer. We increment a counter here so the loop's health
        # check can detect zero-trade days.
        day_state["trade_count"] = day_state.get("trade_count", 0) + len(active)
    # Check if we're approaching end-of-day (23:00 UTC) with no round-trip
    needs_forced_trade = (
        now_utc.hour >= 23
        and not day_state.get("has_round_trip", False)
        and day_state.get("trade_count", 0) == 0
    )
    day_state["needs_forced_trade"] = needs_forced_trade
    state["utc_day_state"] = day_state

    result = {
        "ok": True,
        "timestamp": now_utc.isoformat(),
        "regime": regime.value,
        "fg_value": fg_value,
        "btc_dominance": btc_dom,
        "btc_dom_7d_delta": btc_dom_7d_delta,
        "active_signals": len(active),
        "suppressed_signals": len(suppressed),
        "spec_path": str(spec_path),
        "tokens_with_lag_model": len(lag_model),
        "utc_day": utc_day,
        "needs_forced_trade": needs_forced_trade,
    }
    return result


def run_loop_stdlib(
    cycle_fn: Callable[[dict], dict],
    interval_s: int = 3600,
    max_runs: Optional[int] = None,
    domain: str = DOMAIN,
) -> None:
    """
    Stdlib loop runner using threading.Event for scheduling.
    Handles SIGINT/SIGTERM gracefully.
    Persists state to domains/<domain>/metrics/loop_state.json.
    Logs each run to domains/<domain>/metrics/loop.jsonl.
    """
    stop_event = threading.Event()
    state = _load_state()

    def _handle_signal(signum: int, frame: Any) -> None:
        logger.info("Loop received signal %d — shutting down gracefully", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    run_count = int(state.get("run_count", 0))
    logger.info("Loop starting: interval=%ds max_runs=%s domain=%s", interval_s, max_runs, domain)

    while not stop_event.is_set():
        if max_runs is not None and run_count >= max_runs:
            logger.info("Loop: reached max_runs=%d — stopping", max_runs)
            break

        run_count += 1
        logger.info("Loop cycle %d starting", run_count)
        cycle_start = time.time()

        try:
            result = cycle_fn(state)
        except Exception as exc:
            logger.error("Loop cycle %d error: %s", run_count, exc)
            result = {
                "ok": False,
                "error": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        elapsed = time.time() - cycle_start
        result["run_count"] = run_count
        result["elapsed_s"] = round(elapsed, 2)

        _log_cycle(result)

        state["run_count"] = run_count
        state["last_run"] = result.get("timestamp")
        state["last_status"] = "ok" if result.get("ok") else "error"
        _save_state(state)

        ts = result.get("timestamp", "")[:10]
        summary = (
            f"  Active: {result.get('active_signals', 0)} "
            f"Regime: {result.get('regime', 'N/A')} "
            f"F&G: {result.get('fg_value', 'N/A')}"
        )
        _append_timeline(
            f"{ts} | loop cycle {run_count} — {summary}"
        )

        logger.info("Loop cycle %d done in %.1fs: %s", run_count, elapsed, summary)

        if max_runs is not None and run_count >= max_runs:
            break

        stop_event.wait(timeout=interval_s)

    logger.info("Loop stopped after %d cycles", run_count)


if __name__ == "__main__":
    # `python -m pulselead.loop` -> run the documented refresh loop.
    from .loop_runner import main as _runner_main

    _runner_main()
