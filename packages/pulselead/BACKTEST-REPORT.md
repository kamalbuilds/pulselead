# PULSELEAD Walk-Forward Validation Report

Generated: 2026-06-21 07:54 UTC

## Overview

- Universe: 5 tokens (BNB, CAKE, XVS, ALPACA, BAKE)
- Data range: 2025-06-21 to 2026-06-21
- OOS folds: 2
- Total OOS trades: 0
- Simulated round-trip cost: 140 bps (PRD cost_bps)

## Signal Architecture

PULSELEAD measures the KOL-mention -> social-heat -> price-move lead-lag cascade:

| Layer | Signal | Source |
|-------|--------|--------|
| K (KOL) | Rate-of-change of influencer post count | `/v3/content/posts/top` or volume-ROC proxy |
| S (Social) | Rate-of-change of community mentions | trending rank ROC or volume-ROC proxy |
| P (Price) | Daily close-to-close return | `/v2/cryptocurrency/ohlcv/historical` (VERIFIED) |

Entry fires when K spikes while S and P have not yet caught up, capturing the
earliest detectable point in the retail cascade. Execution is at T+1 open (no lookahead).

## Per-Fold Out-of-Sample Results

> Data note: Real data from CMC fallback

### Fold 7 (OOS: 2025-07-01 to 2025-07-31)

- Train window: 2024-01-01 -> 2025-06-30
- Fitted threshold_K: 2.5 | threshold_S: 1.5
- Trades closed: 0
- Hit rate: 0.0%
- Annualized return: 0.0% | Turnover-adj: 0.0%
- Max drawdown: 0.0% | Sharpe: 0.00
- Avg win: 0.0% | Avg loss: 0.0% | W/L ratio: 0.00

### Fold 8 (OOS: 2025-08-01 to 2025-08-31)

- Train window: 2024-01-01 -> 2025-07-31
- Fitted threshold_K: 2.5 | threshold_S: 1.5
- Trades closed: 0
- Hit rate: 0.0%
- Annualized return: 0.0% | Turnover-adj: 0.0%
- Max drawdown: 0.0% | Sharpe: 0.00
- Avg win: 0.0% | Avg loss: 0.0% | W/L ratio: 0.00

## Aggregate OOS Performance (All Folds)

| Metric | Value | Target |
|--------|-------|--------|
| CAGR (OOS avg) | 0.0% | >15% |
| Sharpe (OOS avg) | 0.00 | >0.8 |
| Max Drawdown (worst fold) | 0.0% | <25% |
| Hit Rate (OOS avg) | 0.0% | >52% |
| Avg W/L Ratio | 0.00 | >1.4 |
| Turnover-Adj Return | 0.0% | >10% |
| Cascade Validity Rate | 0.0% | >55% |
| Lead-Time Stability (sigma) | 0.00d | lower=better |

## Data Notes

- OHLCV: CMC Pro `/v2/cryptocurrency/ohlcv/historical` (VERIFIED, daily bars).
- KOL layer: `/v3/content/posts/top` probed at runtime. On tier restriction (401/403) the
  skill falls back to volume-acceleration as the KOL proxy and documents the substitution.
- Social layer: trending rank ROC from `/v1/cryptocurrency/trending/latest` (snapshot only;
  historical depth limited). Fallback: volume-ROC from OHLCV.
- Fear & Greed regime gate: `/v1/global-metrics/quotes/latest` (VERIFIED).

## Reproducibility

All data fetched from CMC Pro REST (CMC_API_KEY env var). Parquet caches in `data/`.
Reproduce with: `python -m pulselead backtest --universe BNB CAKE XVS`.

## Multi-Horizon Signal Stability

Signal evaluated at multiple time scales to confirm stability:

### Monthly Horizon (1 folds)

- Aggregate CAGR: 0.0%
- Sharpe: 0.00
- Hit Rate: 0.0%
- Total OOS trades: 0
- Cascade validity rate: 0.0%

### Short Monthly Horizon (2 folds)

- Aggregate CAGR: 0.0%
- Sharpe: 0.00
- Hit Rate: 0.0%
- Total OOS trades: 0
- Cascade validity rate: 0.0%
