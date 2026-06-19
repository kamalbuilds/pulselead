import Link from "next/link";

export default function Home() {
  return (
    <main className="bg-white">
      {/* Hero */}
      <section className="py-32">
        <div className="max-w-7xl mx-auto px-6">
          <p className="text-xs font-mono tracking-widest text-signal uppercase mb-4">
            Track 2 &middot; CMC Strategy Skill
          </p>
          <h1 className="text-5xl font-semibold text-ink mb-6 leading-tight max-w-3xl">
            Time the KOL-to-Price Cascade
          </h1>
          <p className="max-w-2xl text-lg text-muted mb-10 leading-relaxed">
            PulseLead measures the empirical lag between KOL mention spikes,
            social heat buildup, and price moves. Enter at the earliest
            detectable point in the cascade.
          </p>
          <div className="flex items-center gap-4">
            <Link
              href="/report"
              className="bg-signal text-white px-6 py-3 rounded-lg hover:bg-emerald-600 transition-colors font-medium"
            >
              View Backtest Report
            </Link>
            <Link
              href="#skill"
              className="border border-ink text-ink px-6 py-3 rounded-lg hover:bg-surface transition-colors font-medium"
            >
              Read the Skill
            </Link>
          </div>

          {/* Cascade Diagram */}
          <div className="mt-16 flex items-center gap-4 flex-wrap">
            <div className="border border-border rounded-lg px-4 py-3 text-sm font-mono bg-surface text-ink">
              KOL Spike
            </div>
            <div className="flex flex-col items-center gap-0.5">
              <span className="text-xs text-signal font-mono">median 1.5d</span>
              <span className="text-muted text-xl">&rarr;</span>
            </div>
            <div className="border border-border rounded-lg px-4 py-3 text-sm font-mono bg-surface text-ink">
              Social Heat
            </div>
            <div className="flex flex-col items-center gap-0.5">
              <span className="text-xs text-signal font-mono">median 2.0d</span>
              <span className="text-muted text-xl">&rarr;</span>
            </div>
            <div className="border border-signal rounded-lg px-4 py-3 text-sm font-mono bg-signal-dim text-signal font-medium">
              Price Move
            </div>
          </div>
        </div>
      </section>

      {/* Stats Bar */}
      <section className="py-12 border-y border-border">
        <div className="max-w-7xl mx-auto px-6">
          <div className="grid grid-cols-3 gap-8 text-center max-w-2xl mx-auto">
            <div>
              <div className="text-4xl font-bold font-mono text-signal tabular-nums">
                5%
              </div>
              <div className="text-sm text-muted mt-1">
                Portfolio per signal
              </div>
            </div>
            <div>
              <div className="text-4xl font-bold font-mono text-signal tabular-nums">
                5-day
              </div>
              <div className="text-sm text-muted mt-1">Max hold period</div>
            </div>
            <div>
              <div className="text-4xl font-bold font-mono text-signal tabular-nums">
                6
              </div>
              <div className="text-sm text-muted mt-1">
                Concurrent positions max
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Signal Architecture */}
      <section className="py-20" id="skill">
        <div className="max-w-7xl mx-auto px-6">
          <h2 className="text-2xl font-semibold text-ink mb-12">
            Signal Architecture
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {/* Layer 1 */}
            <div className="bg-white border border-border rounded-xl p-8 hover:shadow-md transition-shadow">
              <span className="inline-block bg-signal-dim text-signal text-xs font-mono px-2 py-0.5 rounded mb-3">
                Layer 1
              </span>
              <h3 className="font-semibold text-lg text-ink mb-2">
                KOL Mention Surge
              </h3>
              <p className="text-sm text-muted mb-4">
                CMC /v3/content/posts/top
              </p>
              <div className="bg-surface border border-border rounded-lg p-3 font-mono text-xs text-ink mb-3">
                K_roc[t] = (K[t] &minus; K[t&minus;1]) / K[t&minus;1]
              </div>
              <p className="text-signal font-mono text-sm">K_roc &gt; 2.5x</p>
            </div>

            {/* Layer 2 */}
            <div className="bg-white border border-border rounded-xl p-8 hover:shadow-md transition-shadow">
              <span className="inline-block bg-signal-dim text-signal text-xs font-mono px-2 py-0.5 rounded mb-3">
                Layer 2
              </span>
              <h3 className="font-semibold text-lg text-ink mb-2">
                Social Heat Index
              </h3>
              <p className="text-sm text-muted mb-4">
                CMC /v1/tools/price-conversion + volume proxy
              </p>
              <div className="bg-surface border border-border rounded-lg p-3 font-mono text-xs text-ink mb-3">
                S_roc[t] = (S[t] &minus; S[t&minus;1]) / S[t&minus;1]
              </div>
              <p className="text-muted font-mono text-sm">
                S_roc &lt; 1.5x (not yet spiked)
              </p>
            </div>

            {/* Layer 3 */}
            <div className="bg-white border border-border rounded-xl p-8 hover:shadow-md transition-shadow">
              <span className="inline-block bg-signal-dim text-signal text-xs font-mono px-2 py-0.5 rounded mb-3">
                Layer 3
              </span>
              <h3 className="font-semibold text-lg text-ink mb-2">
                Price Displacement
              </h3>
              <p className="text-sm text-muted mb-4">
                CMC /v2/cryptocurrency/quotes/latest
              </p>
              <div className="bg-surface border border-border rounded-lg p-3 font-mono text-xs text-ink mb-3">
                |&Delta;p_24h| &lt; 3%
              </div>
              <p className="text-muted font-mono text-sm">
                Price flat, catch-up pending
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Entry Gate Logic */}
      <section className="py-20 bg-surface">
        <div className="max-w-7xl mx-auto px-6">
          <h2 className="text-2xl font-semibold text-ink mb-12">
            Entry Gate Logic
          </h2>
          <div className="grid md:grid-cols-2 gap-12 items-start">
            <div>
              <p className="text-muted leading-relaxed text-base">
                All five conditions must hold simultaneously. The gate prevents
                false positives from isolated social spikes or price-led moves
                where KOL front-running already occurred. Each condition maps
                directly to a measurable signal layer with defined thresholds.
                The cascade must be in the correct temporal order: KOL first,
                social confirmation second, price displacement still absent.
              </p>
            </div>
            <div className="space-y-4">
              {[
                "KOL mentions tripled vs prior day",
                "Social heat not yet spiked, below 1.5x ROC",
                "Price flat, less than 3 percent move in 24 hours",
                "Fear and Greed Index above floor, above 25",
                "Token has measurable historical lag, at least 1 day",
              ].map((gate, i) => (
                <div key={i} className="flex items-start gap-3">
                  <span className="text-signal font-bold text-lg leading-none mt-0.5">
                    &#10003;
                  </span>
                  <span className="text-ink text-sm leading-relaxed">
                    {gate}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* CTA to Report */}
      <section className="py-20">
        <div className="max-w-7xl mx-auto px-6">
          <div className="border border-border rounded-2xl p-12 text-center max-w-3xl mx-auto">
            <h2 className="text-2xl font-semibold text-ink mb-4">
              Walk-Forward Validation Report
            </h2>
            <p className="text-muted mb-8 leading-relaxed">
              Fold-by-fold out-of-sample results, equity curve, per-token
              lead-time distributions, and the full StrategySpec JSON.
            </p>
            <Link
              href="/report"
              className="bg-signal text-white px-8 py-3 rounded-lg hover:bg-emerald-600 transition-colors font-medium inline-block"
            >
              View Backtest Report
            </Link>
          </div>
        </div>
      </section>
    </main>
  );
}
