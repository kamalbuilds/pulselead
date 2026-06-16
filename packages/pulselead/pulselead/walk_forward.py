"""
Walk-forward expanding-window validation harness.
5 folds (final fold is the long held-out period), no in/out-of-sample overlap.

Methodology (PRD section 5.1):
  Fold 1:  Train 2023-01-01 -> 2023-09-30  | Test 2023-10-01 -> 2023-12-31
  Fold 2:  Train 2023-01-01 -> 2024-03-31  | Test 2024-04-01 -> 2024-06-30
  Fold 3:  Train 2023-01-01 -> 2024-09-30  | Test 2024-10-01 -> 2024-12-31
  Fold 4:  Train 2023-01-01 -> 2025-03-31  | Test 2025-04-01 -> 2025-06-30
  Final:   Train 2023-01-01 -> 2025-09-30  | Test 2025-10-01 -> 2026-05-31

Thresholds + per-token lag model are fitted on each training window and held
constant across the held-out, non-overlapping test window (no in-sample reuse).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from .backtester import BacktestResult, simulate_portfolio
from .lead_lag import fit_lag_model, fit_thresholds, LagStats

logger = logging.getLogger(__name__)

# PRD section 5.1 fold schedule (train_start, train_end, test_start, test_end)
FOLD_SCHEDULE = [
    ("2023-01-01", "2023-09-30", "2023-10-01", "2023-12-31"),
    ("2023-01-01", "2024-03-31", "2024-04-01", "2024-06-30"),
    ("2023-01-01", "2024-09-30", "2024-10-01", "2024-12-31"),
    ("2023-01-01", "2025-03-31", "2025-04-01", "2025-06-30"),
    ("2023-01-01", "2025-09-30", "2025-10-01", "2026-05-31"),
]

# Weekly/monthly short-window folds for signal stability testing across time scales
FOLD_SCHEDULE_SHORT = [
    ("2024-01-01", "2024-06-30", "2024-07-01", "2024-07-31"),
    ("2024-01-01", "2024-07-31", "2024-08-01", "2024-08-31"),
    ("2024-01-01", "2024-08-31", "2024-09-01", "2024-09-30"),
    ("2024-01-01", "2024-09-30", "2024-10-01", "2024-10-31"),
    ("2024-01-01", "2024-10-31", "2024-11-01", "2024-11-30"),
    ("2024-01-01", "2024-11-30", "2024-12-01", "2024-12-31"),
    ("2024-01-01", "2025-06-30", "2025-07-01", "2025-07-31"),
    ("2024-01-01", "2025-07-31", "2025-08-01", "2025-08-31"),
]


@dataclass
class FoldResult:
    fold_num: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    backtest: BacktestResult
    optimized_threshold_K: float
    optimized_threshold_S: float
    lag_model: dict


@dataclass
class ValidationReport:
    folds: List[FoldResult] = field(default_factory=list)
    aggregate_cagr: float = 0.0
    aggregate_sharpe: float = 0.0
    aggregate_max_dd: float = 0.0
    aggregate_hit_rate: float = 0.0
    aggregate_turnover_adj: float = 0.0
    aggregate_win_loss_ratio: float = 0.0
    lead_time_stability_sigma: float = 0.0
    cascade_validity_rate: float = 0.0
    total_trades: int = 0
    universe_size: int = 0
    data_note: str | None = None

    def to_dict(self) -> dict:
        return {
            "aggregate_cagr": round(self.aggregate_cagr, 4),
            "aggregate_sharpe": round(self.aggregate_sharpe, 4),
            "aggregate_max_drawdown": round(self.aggregate_max_dd, 4),
            "aggregate_hit_rate": round(self.aggregate_hit_rate, 4),
            "aggregate_turnover_adj_return": round(self.aggregate_turnover_adj, 4),
            "aggregate_win_loss_ratio": round(self.aggregate_win_loss_ratio, 4),
            "lead_time_stability_sigma": round(self.lead_time_stability_sigma, 4),
            "cascade_validity_rate": round(self.cascade_validity_rate, 4),
            "total_trades": self.total_trades,
            "universe_size": self.universe_size,
            "data_note": self.data_note,
            "folds": [
                {
                    "fold": f.fold_num,
                    "train_start": f.train_start,
                    "train_end": f.train_end,
                    "test_start": f.test_start,
                    "test_end": f.test_end,
                    "threshold_K": f.optimized_threshold_K,
                    "threshold_S": f.optimized_threshold_S,
                    **f.backtest.to_dict(),
                }
                for f in self.folds
            ],
        }


def _select_fold_schedule(merged_df: pd.DataFrame, override: list | None) -> list:
    """
    Auto-select the fold schedule based on available data.

    The main FOLD_SCHEDULE spans 2023-2026 (3 years). If the panel's earliest
    date is less than 18 months before its latest date, fall back to
    FOLD_SCHEDULE_SHORT (2024-2025 monthly windows) so that at least some folds
    have non-empty training and test windows instead of all being silently skipped.

    This resolves the zero-trade problem caused by folds 1-4 having no data in
    the parquet cache (which covers only the trailing 365 days from CoinGecko).
    """
    if override is not None:
        return override
    if merged_df.empty or "date" not in merged_df.columns:
        return FOLD_SCHEDULE_SHORT
    date_col = pd.to_datetime(merged_df["date"])
    span_days = (date_col.max() - date_col.min()).days
    if span_days < 18 * 30:  # less than ~18 months
        logger.info(
            "Data span is %d days (< 18 months) — using FOLD_SCHEDULE_SHORT "
            "(2024-2025 monthly windows) instead of 3-year FOLD_SCHEDULE",
            span_days,
        )
        return FOLD_SCHEDULE_SHORT
    return FOLD_SCHEDULE


def run_walk_forward(
    merged_df: pd.DataFrame,
    symbols: List[str],
    params: dict | None = None,
    optimize_thresholds: bool = True,
    data_note: str | None = None,
    _fold_schedule_override: list | None = None,
) -> ValidationReport:
    """
    Expanding-window walk-forward validation over the PRD fold schedule.
    Thresholds + per-token lag model are fitted on each training window and held
    constant across the held-out test window (no in-sample reuse).

    _fold_schedule_override: replace FOLD_SCHEDULE for multi-horizon evaluation.
    """
    if params is None:
        params = {}

    report = ValidationReport(universe_size=len(symbols), data_note=data_note)
    all_lag_KS_medians: List[float] = []
    all_cascade_rates: List[float] = []

    fold_schedule = _select_fold_schedule(merged_df, _fold_schedule_override)
    for fold_num, (tr_start, tr_end, te_start, te_end) in enumerate(fold_schedule, 1):
        train_df = merged_df[
            (merged_df["date"] >= pd.Timestamp(tr_start)) & (merged_df["date"] <= pd.Timestamp(tr_end))
        ].copy()
        test_df = merged_df[
            (merged_df["date"] >= pd.Timestamp(te_start)) & (merged_df["date"] <= pd.Timestamp(te_end))
        ].copy()

        if train_df.empty or test_df.empty:
            logger.warning(
                "Fold %d: insufficient data (train=%d, test=%d) — skipping",
                fold_num, len(train_df), len(test_df),
            )
            continue

        if optimize_thresholds:
            tK, tS = fit_thresholds(train_df, symbols)
        else:
            tK = params.get("threshold_K", 2.5)
            tS = params.get("threshold_S", 1.5)

        lag_model: dict[str, LagStats] = {}
        for sym in symbols:
            stats = fit_lag_model(train_df, sym, tK, tS)
            lag_model[sym] = stats
            if stats.event_count > 0:
                all_lag_KS_medians.append(stats.lag_KS_median_days)
                all_cascade_rates.append(stats.cascade_validity_rate)

        fold_params = {**params, "threshold_K": tK, "threshold_S": tS}
        backtest = simulate_portfolio(
            merged_df=test_df,
            lag_model=lag_model,
            params=fold_params,
            start_date=te_start,
            end_date=te_end,
        )

        report.folds.append(
            FoldResult(
                fold_num=fold_num,
                train_start=tr_start,
                train_end=tr_end,
                test_start=te_start,
                test_end=te_end,
                backtest=backtest,
                optimized_threshold_K=tK,
                optimized_threshold_S=tS,
                lag_model=lag_model,
            )
        )
        logger.info(
            "Fold %d OOS: trades=%d hit=%.1f%% CAGR=%.1f%% Sharpe=%.2f MaxDD=%.1f%%",
            fold_num, backtest.total_trades, backtest.hit_rate * 100,
            backtest.cagr * 100, backtest.sharpe, backtest.max_drawdown * 100,
        )

    if report.folds:
        _aggregate(report)
    if all_lag_KS_medians:
        report.lead_time_stability_sigma = float(np.std(all_lag_KS_medians))
    if all_cascade_rates:
        report.cascade_validity_rate = float(np.mean(all_cascade_rates))

    return report


def run_walk_forward_multi_horizon(
    merged_df: pd.DataFrame,
    symbols: List[str],
    horizons: List[str] | None = None,
    params: dict | None = None,
    data_note: str | None = None,
) -> dict:
    """
    Run walk-forward validation at multiple time-scale horizons.

    horizons: list of horizon names to evaluate. Options: "monthly" (default 5-fold),
              "short_monthly" (8 short monthly folds for stability testing).
    Returns: dict[horizon_name -> ValidationReport]
    """
    if horizons is None:
        horizons = ["monthly", "short_monthly"]
    if params is None:
        params = {}

    results: dict[str, ValidationReport] = {}

    schedule_map = {
        "monthly": FOLD_SCHEDULE,
        "short_monthly": FOLD_SCHEDULE_SHORT,
    }

    for horizon in horizons:
        schedule = schedule_map.get(horizon)
        if schedule is None:
            logger.warning("Unknown horizon '%s' — skipping", horizon)
            continue
        logger.info("Running walk-forward horizon '%s' (%d folds)", horizon, len(schedule))
        report = run_walk_forward(
            merged_df=merged_df,
            symbols=symbols,
            params=params,
            optimize_thresholds=True,
            data_note=data_note,
            _fold_schedule_override=schedule,
        )
        results[horizon] = report

    return results


def _aggregate(report: ValidationReport) -> None:
    folds = report.folds
    returns = [f.backtest.annualized_return for f in folds if f.backtest.total_trades > 0]
    turnover = [f.backtest.turnover_adj_return for f in folds if f.backtest.total_trades > 0]
    sharpes = [f.backtest.sharpe for f in folds if f.backtest.total_trades > 0]
    dds = [f.backtest.max_drawdown for f in folds]
    hit_rates = [f.backtest.hit_rate for f in folds if f.backtest.total_trades > 0]
    wlr = [f.backtest.win_loss_ratio for f in folds if f.backtest.total_trades > 0]

    report.aggregate_cagr = float(np.mean(returns)) if returns else 0.0
    report.aggregate_turnover_adj = float(np.mean(turnover)) if turnover else 0.0
    report.aggregate_sharpe = float(np.mean(sharpes)) if sharpes else 0.0
    report.aggregate_max_dd = float(np.min(dds)) if dds else 0.0
    report.aggregate_hit_rate = float(np.mean(hit_rates)) if hit_rates else 0.0
    report.aggregate_win_loss_ratio = float(np.mean(wlr)) if wlr else 0.0
    report.total_trades = sum(f.backtest.total_trades for f in folds)
