"""
Report renderer: produces BACKTEST-REPORT.md and validation_report.json,
plus a prose summary for an emitted StrategySpec.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .walk_forward import ValidationReport
from .emitter import StrategySpec


def render_validation_report(
    report: ValidationReport,
    output_dir: Path | str,
    universe: list[str],
    data_range: str,
    data_note: str | None = None,
    multi_horizon_results: dict | None = None,
) -> tuple[Path, Path]:
    """
    Write BACKTEST-REPORT.md and validation_report.json to output_dir.
    Returns (md_path, json_path).
    multi_horizon_results: optional dict[horizon_name -> ValidationReport] to append.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    note = data_note or report.data_note

    universe_str = ", ".join(universe[:12]) + ("..." if len(universe) > 12 else "")
    lines = [
        "# PULSELEAD Walk-Forward Validation Report",
        "",
        f"Generated: {generated}",
        "",
        "## Overview",
        "",
        f"- Universe: {len(universe)} tokens ({universe_str})",
        f"- Data range: {data_range}",
        f"- OOS folds: {len(report.folds)}",
        f"- Total OOS trades: {report.total_trades}",
        "- Simulated round-trip cost: 140 bps (PRD cost_bps)",
        "",
        "## Signal Architecture",
        "",
        "PULSELEAD measures the KOL-mention -> social-heat -> price-move lead-lag cascade:",
        "",
        "| Layer | Signal | Source |",
        "|-------|--------|--------|",
        "| K (KOL) | Rate-of-change of influencer post count | `/v3/content/posts/top` or volume-ROC proxy |",
        "| S (Social) | Rate-of-change of community mentions | trending rank ROC or volume-ROC proxy |",
        "| P (Price) | Daily close-to-close return | `/v2/cryptocurrency/ohlcv/historical` (VERIFIED) |",
        "",
        "Entry fires when K spikes while S and P have not yet caught up, capturing the",
        "earliest detectable point in the retail cascade. Execution is at T+1 open (no lookahead).",
        "",
        "## Per-Fold Out-of-Sample Results",
        "",
    ]
    if note:
        lines += [f"> Data note: {note}", ""]

    for fold in report.folds:
        bt = fold.backtest
        lines += [
            f"### Fold {fold.fold_num} (OOS: {fold.test_start} to {fold.test_end})",
            "",
            f"- Train window: {fold.train_start} -> {fold.train_end}",
            f"- Fitted threshold_K: {fold.optimized_threshold_K} | threshold_S: {fold.optimized_threshold_S}",
            f"- Trades closed: {bt.total_trades}",
            f"- Hit rate: {bt.hit_rate * 100:.1f}%",
            f"- Annualized return: {bt.annualized_return * 100:.1f}% | Turnover-adj: {bt.turnover_adj_return * 100:.1f}%",
            f"- Max drawdown: {bt.max_drawdown * 100:.1f}% | Sharpe: {bt.sharpe:.2f}",
            f"- Avg win: {bt.avg_win * 100:.1f}% | Avg loss: {bt.avg_loss * 100:.1f}% | W/L ratio: {bt.win_loss_ratio:.2f}",
            "",
        ]

    lines += [
        "## Aggregate OOS Performance (All Folds)",
        "",
        "| Metric | Value | Target |",
        "|--------|-------|--------|",
        f"| CAGR (OOS avg) | {report.aggregate_cagr * 100:.1f}% | >15% |",
        f"| Sharpe (OOS avg) | {report.aggregate_sharpe:.2f} | >0.8 |",
        f"| Max Drawdown (worst fold) | {report.aggregate_max_dd * 100:.1f}% | <25% |",
        f"| Hit Rate (OOS avg) | {report.aggregate_hit_rate * 100:.1f}% | >52% |",
        f"| Avg W/L Ratio | {report.aggregate_win_loss_ratio:.2f} | >1.4 |",
        f"| Turnover-Adj Return | {report.aggregate_turnover_adj * 100:.1f}% | >10% |",
        f"| Cascade Validity Rate | {report.cascade_validity_rate * 100:.1f}% | >55% |",
        f"| Lead-Time Stability (sigma) | {report.lead_time_stability_sigma:.2f}d | lower=better |",
        "",
        "## Data Notes",
        "",
        "- OHLCV: CMC Pro `/v2/cryptocurrency/ohlcv/historical` (VERIFIED, daily bars).",
        "- KOL layer: `/v3/content/posts/top` probed at runtime. On tier restriction (401/403) the",
        "  skill falls back to volume-acceleration as the KOL proxy and documents the substitution.",
        "- Social layer: trending rank ROC from `/v1/cryptocurrency/trending/latest` (snapshot only;",
        "  historical depth limited). Fallback: volume-ROC from OHLCV.",
        "- Fear & Greed regime gate: `/v1/global-metrics/quotes/latest` (VERIFIED).",
        "",
        "## Reproducibility",
        "",
        "All data fetched from CMC Pro REST (CMC_API_KEY env var). Parquet caches in `data/`.",
        "Reproduce with: `python -m pulselead backtest --universe BNB CAKE XVS`.",
        "",
    ]

    if multi_horizon_results:
        lines += [
            "## Multi-Horizon Signal Stability",
            "",
            "Signal evaluated at multiple time scales to confirm stability:",
            "",
        ]
        for horizon_name, h_report in multi_horizon_results.items():
            if not h_report.folds:
                continue
            lines += [
                f"### {horizon_name.replace('_', ' ').title()} Horizon ({len(h_report.folds)} folds)",
                "",
                f"- Aggregate CAGR: {h_report.aggregate_cagr * 100:.1f}%",
                f"- Sharpe: {h_report.aggregate_sharpe:.2f}",
                f"- Hit Rate: {h_report.aggregate_hit_rate * 100:.1f}%",
                f"- Total OOS trades: {h_report.total_trades}",
                f"- Cascade validity rate: {h_report.cascade_validity_rate * 100:.1f}%",
                "",
            ]

    md_path = output_dir / "BACKTEST-REPORT.md"
    md_path.write_text("\n".join(lines))

    json_path = output_dir / "validation_report.json"
    payload = report.to_dict()
    payload["skill"] = "pulselead"
    payload["version"] = "1.0.0"
    payload["universe"] = universe
    payload["data_range"] = data_range
    payload["generated_at"] = generated
    if note:
        payload["data_note"] = note
    if multi_horizon_results:
        payload["multi_horizon"] = {
            name: h.to_dict() for name, h in multi_horizon_results.items()
        }
    json_path.write_text(json.dumps(payload, indent=2, default=str))

    return md_path, json_path


def render_spec_summary(spec: StrategySpec) -> str:
    """Render a human-readable prose summary of a StrategySpec."""
    sig_date = spec.active_signals[0].signal_date if spec.active_signals else "N/A"
    lines = [f"PulseLead signal generated for {sig_date}:", ""]

    if spec.active_signals:
        for sig in spec.active_signals:
            lag = spec.per_token_lags.get(sig.token)
            lines += [
                f"ACTIVE ENTRY SIGNAL — {sig.token}",
                f"  KOL mention spike: {sig.K_roc:.2f}x (threshold: {spec.parameters.threshold_K}x) — TRIGGERED",
                f"  Social heat ROC: {sig.S_roc:.2f}x — "
                + ("below threshold, lag still open" if sig.S_roc < spec.parameters.threshold_S else "SPIKED"),
                f"  24h price move: {sig.P_ret_24h * 100:+.1f}%",
            ]
            if lag:
                lines += [
                    f"  Historical KOL->Social lag: {lag.lag_KS_median_days:.1f} days median",
                    f"  Historical Social->Price lag: {lag.lag_SP_median_days:.1f} days median",
                    f"  Cascade validity rate: {lag.cascade_validity_rate * 100:.0f}%",
                ]
            lines += [
                "  Entry: next open (T+1)",
                f"  Exit target: {sig.exit_target_date}",
                f"  Stop loss: {sig.stop_loss_price if sig.stop_loss_price is not None else 'N/A'}",
                f"  Allocation: {sig.allocation_pct * 100:.0f}% of portfolio",
                f"  Confidence: {sig.confidence}",
                "",
            ]
    else:
        lines.append("No active entry signals for this date.")
        for sup in spec.suppressed_signals[:5]:
            lines.append(f"  Suppressed: {sup.token} — {sup.reason} (K_roc={sup.K_roc})")

    if spec.data_note:
        lines += ["", f"Note: {spec.data_note}"]
    return "\n".join(lines)
