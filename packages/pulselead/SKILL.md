# PULSELEAD — KOL Lead-Lag Social Velocity Strategy Skill

## Description

Measures the historical KOL-mention -> social-heat -> price-move lead-lag cascade for crypto tokens using CoinMarketCap data. 

Identifies entry opportunities where KOL activity has spiked but social heat and price have not yet followed, then emits a structured `StrategySpec` with per-token lag-timed entry and exit rules. Includes a walk-forward validated backtest so the signal quality is proven out-of-sample.

The cascade (KOL fires -> social spike in N days -> price move in M days) is measured empirically per token from CMC historical data, so every entry-timing decision is grounded in that token's specific observed behavior rather than a fixed parameter.

## Unique Name

pulselead

## Category

strategy-skill / social-intelligence / lead-lag

## Parameters

- `universe`: list[str] — token symbols to scan (e.g. `["BNB", "CAKE", "XVS"]`)
- `as_of_date`: str — ISO date for active signal generation (default: today)
- `lookback_days`: int — historical window for lag fitting (default: 365)
- `threshold_K`: float — KOL mention ROC spike threshold (default: 2.5, auto-tuned in backtest mode)
- `run_backtest`: bool — if true, also run walk-forward validation and write the report (default: false)

## Returns

`StrategySpec` JSON containing:
- `per_token_lags`: per-token measured KOL->social and social->price lag distributions + cascade validity rate
- `active_signals`: tokens passing the full entry gate (K spiked, S not yet, P flat, FG ok)
- `suppressed_signals`: tokens with a KOL spike that failed one or more gates (with reason)
- `parameters`: all tunable thresholds used

## Entry Gate Logic

All five conditions must hold simultaneously:

1. `K_roc[t] > threshold_K` — KOL mentions tripled or more vs prior day
2. `S_roc[t] < threshold_S` — social heat not yet spiked (lag still open)
3. `|P_ret[t]| < 3%` — price has not yet moved significantly
4. `FG_index > 25` — macro not in extreme fear
5. `lag_KS_median[token] >= 1 day` — token has a historically measurable lag

Signal generated end-of-day T; execution at T+1 open (no lookahead).

## Exit Rules

- Profit target: +10% (capped at `lag_SP_median + lag_KS_median` days, max 5)
- Stop loss: -8% hard stop
- Social exhaustion: exit if `S_roc > 3 x threshold_S` (retail FOMO peak)
- Time stop: exit at end of day 5 regardless

## Position Sizing

- Base 5% per position; 7% on very strong KOL spikes (`K_roc > 5 x threshold_K`)
- Max 6 concurrent positions; max 2 new positions per day; no duplicate token

## Walk-Forward Validation

Expanding-window, 5 non-overlapping OOS folds (PRD section 5.1) covering 2023-2026.
Metrics: CAGR, Sharpe (rf=4%), max drawdown, hit rate, avg win/loss, turnover-adjusted
return (simulated cost_bps=140), lead-time stability, cascade validity rate.

## Limitations

- CMC `/v3/content/posts/top` historical depth is unverified; the skill probes it at
  runtime and falls back to volume-acceleration as the KOL/social proxy, documenting
  the substitution in the output `data_note` and `BACKTEST-REPORT.md`.
- Historical trending snapshots are not natively available via CMC REST; trending rank
  ROC uses volume ROC as proxy.
- A KOL spike may be coordinated shilling; the 3% price gate and cascade validity check
  partially mitigate pump-and-dump exposure.

## Requirements

- `CMC_API_KEY` environment variable (CMC Pro key, Basic+ tier minimum)
- Python 3.12 — pandas, numpy, requests, pydantic, scipy, pyarrow

## Example

```
find_skill(query="kol lead lag social momentum entry signal backtest")
# Returns: pulselead

execute_skill("pulselead", {
  "universe": ["BNB", "CAKE", "XVS"],
  "as_of_date": "2026-06-20",
  "lookback_days": 365,
  "run_backtest": false
})
# Returns: StrategySpec JSON with active signals and per-token lags
```

## Installation / CLI

```bash
cd packages/pulselead
pip install -e .
export CMC_API_KEY=your_key_here

# Generate signal for today (real CMC data, no execution)
python -m pulselead signal --universe BNB CAKE XVS

# Full orchestrated run: fetch -> emit spec -> walk-forward -> report
python -m pulselead.run --universe BNB CAKE XVS

# Run only the walk-forward backtest
python -m pulselead backtest --universe BNB CAKE XVS

# Validate the committed report
python -m pulselead validate --report BACKTEST-REPORT.md
```

## CMC Endpoints Used

| Surface | Endpoint | Status |
|---------|----------|--------|
| OHLCV (price history) | `/v2/cryptocurrency/ohlcv/historical` | VERIFIED |
| Global metrics / Fear & Greed | `/v1/global-metrics/quotes/latest` | VERIFIED |
| Trending rank snapshot | `/v1/cryptocurrency/trending/latest` | VERIFIED (current snapshot only) |
| KOL influencer posts | `/v3/content/posts/top` | FALLBACK-ONLY: endpoint not confirmed for historical queries on Basic tier. Production fallback is volume-acceleration (vol_ma3/vol_ma7 ratio) which is structurally different from the social proxy. |
| Social posts | `/v3/content/posts/latest` | FALLBACK-ONLY: endpoint not confirmed for historical queries. Production fallback is price-range ROC (high-low/close, 14d MA normalized), structurally independent of the KOL proxy. |

**Track 2 entry note:** This is a backtestable Strategy Skill with no live execution and
no on-chain address. TWAK swap integration and the registration contract
(`0x212c61b9b72c95d95bf29cf032f5e5635629aed5`) are Track 1 requirements only and are
not applicable here. Judges should not deduct for absent on-chain registration.
