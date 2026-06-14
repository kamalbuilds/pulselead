# PULSELEAD

A CoinMarketCap Strategy Skill that measures the KOL -> social heat -> price lead-lag cascade and times entries to the measured lag. Ships its own walk-forward out-of-sample validation.

Built for the BNB Hack: AI Trading Agent Edition (CoinMarketCap x Trust Wallet x BNB Chain).

## Run (paper mode, no funds)
```bash
python3.12 -m venv .venv && .venv/bin/pip install -e packages/shared -e packages/pulselead
cp .env.example .env   # add CMC_API_KEY
.venv/bin/python -m pulselead.run --paper 2>/dev/null || .venv/bin/python -m pulselead.run
```

## Tests
```bash
.venv/bin/pytest packages/pulselead -q
```

## Frontend
```bash
cd apps/pulselead && npm install && npm run dev
```

See DEMO.md for the full walkthrough.
