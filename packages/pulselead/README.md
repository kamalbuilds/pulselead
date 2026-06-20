# PULSELEAD

KOL Lead-Lag Social Velocity Strategy Skill for the CoinMarketCap Agent Hub (Track 2).

Measures the empirical KOL-mention -> social-heat -> price-move cascade per token using
CoinMarketCap data, then fires an entry signal when KOL activity spikes while social heat
and price have not yet followed. Emits a structured, backtestable `StrategySpec` JSON and
ships a walk-forward out-of-sample validator so the signal is proven, not asserted.

This is a Track 2 backtestable skill: no live execution, no on-chain address.

## Why it is different

Every catalogued CMC Track-2 skill emits a single level-based factor (RSI, Fear & Greed,
regime gate, depeg). PULSELEAD computes signal acceleration (rate-of-change) across a
three-layer social cascade and measures, per token, the historical lag between each layer.
The strategy is parameterized by empirical measurement, not by the author's intuition.

## Architecture

```
CMC Pro API
  /v2/cryptocurrency/ohlcv/historical    price history      (VERIFIED)
  /v1/global-metrics/quotes/latest       Fear & Greed gate  (VERIFIED)
  /v1/cryptocurrency/trending/latest     trending snapshot  (current only)
  /v3/content/posts/top                  KOL content        (CONFIRM; volume-ROC fallback)
        |
        v
  fetcher.py   -> parquet cache in ./data/  (retry + rate-limit backoff)
        |
        v
  roc.py       -> K_roc, S_roc, P_ret per token per day
        |
        v
  lead_lag.py  -> per-token LagStats (KS lag, SP lag, cascade validity, threshold grid-search)
        |
        v
  emitter.py   -> StrategySpec JSON (pydantic v2, schema-validated)
        |
        v
  backtester.py -> portfolio simulation, signal T -> entry T+1 open (no lookahead)
        |
        v
  walk_forward.py -> 5-fold expanding-window OOS validation
        |
        v
  report.py    -> BACKTEST-REPORT.md + validation_report.json
        |
        v
  run.py / cli.py -> entrypoints (python -m pulselead.run | python -m pulselead <cmd>)
```

## Quickstart (paper / read-only)

```bash
cd packages/pulselead
pip install -e .                       # or: ../../.venv/bin/pip install -e .
export CMC_API_KEY=your_cmc_pro_key    # never commit; see .env.example

# Emit a StrategySpec for today on real CMC data (no trading, no signing)
python -m pulselead signal --universe BNB CAKE XVS

# Full orchestrated run: fetch -> spec -> walk-forward -> report
python -m pulselead.run --universe BNB CAKE XVS

# Walk-forward backtest only (writes BACKTEST-REPORT.md + validation_report.json)
python -m pulselead backtest --universe BNB CAKE XVS

# Validate a committed report is present and complete
python -m pulselead validate --report BACKTEST-REPORT.md
```

## StrategySpec schema (emitted deliverable)

See `pulselead/emitter.py` (pydantic models). Top-level keys:
`skill, version, generated_at, universe, parameters, per_token_lags, active_signals,
suppressed_signals, data_note`. Each `active_signal` carries `entry_action=BUY_OPEN_T1`,
`exit_target_date`, `stop_loss_price`, `allocation_pct`, `confidence`, and the per-token
lag estimates that timed it.

## Tests

```bash
cd /Users/kamal/Desktop/BNB/build
.venv/bin/pytest packages/pulselead -q
```

All tests use injected DataFrames (no live CMC calls), including a known-lag injection
test that asserts the lead-lag engine recovers a planted 2-day KOL->social lag, and a
no-lookahead test that asserts entries fill at T+1 open.

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `CMC_API_KEY` | Yes | CoinMarketCap Pro API key (Basic+ tier). Set in the shell or `build/.env`. |

## Track 2 only: no TWAK swap or on-chain registration

PULSELEAD is a **Track 2 skill submission** only. It does not perform live execution and
does not require on-chain registration (`0x212c61b9b72c95d95bf29cf032f5e5635629aed5`).
That contract and the TWAK swap interface are Track 1 requirements. Track 2 is evaluated
entirely on the quality of the submitted StrategySpec JSON + walk-forward report.

To wire PULSELEAD signals into a Track-1 agent, feed `active_signals` into the TWAK swap
path (`shared.twak`) as buy intents. That integration lives in Track-1 packages (e.g.
packages/aegis, packages/polymath), not here.

## Timeline

2026-06-20 | v1.0 built and tested — 43 unit tests pass; CMC OHLCV + global-metrics path verified on the live Pro key; KOL/social use the documented volume-ROC fallback.
