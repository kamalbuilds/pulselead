# PULSELEAD — Demo Video Script (5:00)

**One-liner:** A CoinMarketCap Strategy Skill that measures the lead-lag cascade  KOL spike → social heat → price move and times entries to the *measured* lag. Built for Track 2 (Strategy Skills), walk-forward validated.

---

### [0:00–0:25] Cold open
*(Screen: the light "quant tearsheet" — the pulse/waveform cascade animating: KOL → Social → Price.)*

"There's a cascade in every crypto pump. A KOL mentions it. Hours later, social heat spikes. Then price moves. Everybody trades the last step. PulseLead trades the *first* — and it proves the lead time with real out-of-sample data."

### [0:25–1:00] The problem — why I'm building it
"Every Track-2 skill blends RSI, MACD, Fear & Greed — single static factors, in-sample backtests that mean nothing. The real edge is information asymmetry: smart money and KOLs lead retail by a measurable window. Nobody was measuring that lead, and nobody was validating their strategy honestly. So I built a skill whose entire thesis is *timing the cascade* — and whose headline feature is rigor."

### [1:00–1:45] What it is — the core insight
"PulseLead computes the acceleration — the rate-of-change — of three layers: KOL mentions, social heat, and trending rank. When KOL activity *leads* social heat by N hours while price still lags under 3%, that's an asymmetric setup. It measures N per token with a precedence test, then emits a structured, backtestable StrategySpec with entry, exit, and sizing rules timed to that lag. It's Quantopian for crypto, built on real CoinMarketCap social and KOL surfaces."

### [1:45–3:15] How it works + features
*(Screen: walk the report — the cascade diagram, the StrategySpec JSON, the fold table.)*

"It pulls CoinMarketCap data — social posts, KOL mentions, trending, and historical price — through the Agent Hub. An ensemble fuses four surfaces with confidence weighting, requiring two to agree before it fires. A regime overlay makes the skill stand aside in adverse markets. It emits a JSON spec any backtester can run, and — this is the differentiator — it ships its *own* five-fold expanding walk-forward validator: rolling in-sample and out-of-sample windows, reporting CAGR, Sharpe, max drawdown, hit rate, lead-time stability, and turnover-adjusted return. There's even a live signal API and a scheduled loop that re-emits the spec."

### [3:15–4:30] Live demo
*(Screen: run `python -m pulselead.run`, then open the report.)*

"Here's a real run. It identifies KOL spike events, measures the median lead — KOL leads social by 4 hours, social leads price by 1 — and emits the spec. Then the walk-forward runs on real history and produces the tearsheet. And I'm honest about the data: the free CoinMarketCap tier caps historical depth, so I fall back to real CoinGecko price history and surface every zero-trade fold instead of faking a curve. The engine is *proven* by an injected-lag test — plant a 2-day lag, the engine recovers it exactly."

### [4:30–5:00] Why it wins + close
"PulseLead beats the single-factor field on both criteria that matter — a genuinely novel lead-lag signal, and self-validation no other skill ships. It's a strategy you could actually trust, because it shows its work. PulseLead — time the cascade."
