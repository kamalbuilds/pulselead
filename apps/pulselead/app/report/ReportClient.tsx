"use client";

import { useEffect, useState } from "react";
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

interface LiveSignal {
  token?: string;
  K_roc?: number;
  S_roc?: number;
  P_ret_24h?: number;
  confidence?: string;
  allocation_pct?: number;
  surfaces_fired?: string[];
  ensemble_confidence?: number;
}

interface LiveRegime {
  regime?: string;
  fg_value?: number;
  btc_dominance?: number;
}

interface LiveSignalsData {
  regime?: LiveRegime | null;
  signals?: { active_signals?: LiveSignal[]; suppressed_count?: number } | null;
  spec?: unknown;
  error?: string | null;
  backend_url?: string;
}

interface Fold {
  fold?: string | number;
  train_start?: string;
  train_end?: string;
  test_start?: string;
  test_end?: string;
  total_trades?: number;
  hit_rate?: number;
  cagr?: number;
  annualized_return?: number;
  turnover_adj_return?: number;
  max_drawdown?: number;
  sharpe?: number;
  threshold_K?: number;
  threshold_S?: number;
}

interface TokenLag {
  lag_KS_median_days?: number;
  lag_SP_median_days?: number;
  cascade_validity_rate?: number;
  event_count?: number;
}

interface ValidationReport {
  aggregate_cagr?: number;
  aggregate_sharpe?: number;
  aggregate_max_drawdown?: number;
  aggregate_hit_rate?: number;
  aggregate_win_loss_ratio?: number;
  cascade_validity_rate?: number;
  lead_time_stability_sigma?: number;
  total_trades?: number;
  folds?: Fold[];
}

interface StrategySpec {
  per_token_lags?: Record<string, TokenLag>;
  [key: string]: unknown;
}

interface ReportData {
  validationReport: ValidationReport;
  strategySpec: StrategySpec;
  backtestMd: string;
}

function formatPct(val: number | undefined | null, decimals = 1): string {
  if (val == null || isNaN(val as number)) return "N/A";
  // if already large (>1), treat as raw percent; otherwise multiply by 100
  const pct = Math.abs(val) > 1 ? val : val * 100;
  return pct.toFixed(decimals) + "%";
}

function formatNum(val: number | undefined | null, decimals = 2): string {
  if (val == null || isNaN(val as number)) return "N/A";
  return Number(val).toFixed(decimals);
}

function formatDays(val: number | undefined | null, decimals = 1): string {
  if (val == null || isNaN(val as number)) return "N/A";
  return Number(val).toFixed(decimals) + "d";
}

function buildEquityCurve(folds: Fold[]) {
  // Fold returns (annualized_return / cagr) are stored as fractions (0.0 = flat).
  let equity = 100;
  const data: { period: string; equity: number }[] = [
    { period: "Start", equity: 100 },
  ];
  for (const fold of folds ?? []) {
    const ret = fold.annualized_return ?? fold.cagr ?? 0;
    equity = equity * (1 + (ret ?? 0));
    data.push({
      period: fold.test_start
        ? fold.test_start.slice(0, 7)
        : `Fold ${fold.fold ?? data.length}`,
      equity: parseFloat(equity.toFixed(2)),
    });
  }
  return data;
}

export default function ReportClient() {
  const [data, setData] = useState<ReportData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [liveData, setLiveData] = useState<LiveSignalsData | null>(null);

  useEffect(() => {
    fetch("/api/report")
      .then((r) => r.json())
      .then((d) => {
        if (d.error) {
          setError(d.error);
        } else {
          setData(d);
        }
        setLoading(false);
      })
      .catch((err) => {
        setError(String(err));
        setLoading(false);
      });

    // Also fetch live signals from the Python backend (non-blocking)
    fetch("/api/signals")
      .then((r) => r.json())
      .then((d) => setLiveData(d))
      .catch(() => {
        // Python backend may not be running; degrade gracefully
        setLiveData({ error: "Python backend not reachable", regime: null, signals: null });
      });
  }, []);

  if (loading) {
    return (
      <div className="py-20 text-center text-muted font-mono text-sm">
        Loading report...
      </div>
    );
  }

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded-xl p-6 text-sm text-red-900">
        <strong className="font-mono">Error loading report:</strong> {error}
      </div>
    );
  }

  if (!data) return null;

  const { validationReport, strategySpec } = data;
  const folds = validationReport.folds ?? [];
  const perTokenLags = strategySpec?.per_token_lags ?? {};
  const tokenEntries = Object.entries(perTokenLags);

  const metrics = [
    {
      label: "CAGR",
      value: formatPct(validationReport.aggregate_cagr, 1),
    },
    {
      label: "Sharpe Ratio",
      value: formatNum(validationReport.aggregate_sharpe, 2),
    },
    {
      label: "Max Drawdown",
      value: formatPct(validationReport.aggregate_max_drawdown, 1),
    },
    {
      label: "Hit Rate",
      value: formatPct(validationReport.aggregate_hit_rate, 1),
    },
    {
      label: "Win/Loss",
      value: formatNum(validationReport.aggregate_win_loss_ratio, 2),
    },
    {
      label: "Cascade Validity",
      value: formatPct(validationReport.cascade_validity_rate, 1),
    },
    {
      label: "Lead Stability",
      value: formatDays(validationReport.lead_time_stability_sigma, 2),
    },
    {
      label: "Total Trades",
      value:
        validationReport.total_trades != null
          ? String(validationReport.total_trades)
          : "N/A",
    },
  ];

  const equityData = buildEquityCurve(folds);

  const barData = tokenEntries.map(([sym, d]) => ({
    token: sym.toUpperCase(),
    KS: d.lag_KS_median_days ?? 0,
    SP: d.lag_SP_median_days ?? 0,
  }));

  return (
    <div>
      {/* Data Limitation Callout */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-6 mb-10 text-sm text-amber-900">
        <strong className="font-mono">Data source note:</strong> CMC Pro free
        tier returns 403 on historical OHLCV endpoints. This report uses
        CoinGecko free daily price history as a fallback data source. The KOL
        and social layers use volume-ROC as proxy signals. Zero-trade folds
        reflect the gap between simulated signal conditions and live CMC data
        access, a documented constraint, not a system error.
      </div>

      {/* Metrics Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-6 mb-10">
        {metrics.map((m) => (
          <div
            key={m.label}
            className="bg-surface border border-border rounded-xl p-6"
          >
            <div className="text-xs text-muted uppercase tracking-wide mb-2">
              {m.label}
            </div>
            <div
              className={`text-3xl font-bold font-mono tabular-nums ${
                m.value === "N/A" ? "text-muted text-2xl" : "text-ink"
              }`}
            >
              {m.value}
            </div>
          </div>
        ))}
      </div>

      {/* Equity Curve */}
      <div className="bg-white border border-border rounded-xl p-6 mb-10">
        <div className="text-sm font-mono text-muted mb-4">
          Equity Curve (Base $100k)
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart
            data={equityData}
            margin={{ top: 5, right: 20, bottom: 5, left: 10 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
            <XAxis
              dataKey="period"
              tick={{ fontSize: 11 }}
              stroke="#e5e7eb"
            />
            <YAxis
              tick={{ fontSize: 11 }}
              stroke="#e5e7eb"
              tickFormatter={(v) => "$" + v}
              domain={["auto", "auto"]}
            />
            <Tooltip
              formatter={(v) => ["$" + Number(v).toFixed(2), "Equity"]}
              contentStyle={{
                border: "1px solid #e5e7eb",
                borderRadius: "8px",
                fontSize: "12px",
              }}
            />
            <Line
              type="monotone"
              dataKey="equity"
              stroke="#10b981"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Fold Table */}
      <div className="mb-10">
        <h2 className="text-xl font-semibold text-ink mb-4">Fold Results</h2>
        <div className="border border-border rounded-xl overflow-hidden">
          <table className="w-full text-sm">
            <thead className="bg-surface">
              <tr>
                {[
                  "Fold",
                  "Train Window",
                  "OOS Period",
                  "Trades",
                  "Hit Rate",
                  "Ann. Return",
                  "Max DD",
                  "Sharpe",
                ].map((h) => (
                  <th
                    key={h}
                    className="px-4 py-3 text-left text-xs text-muted uppercase tracking-wide"
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {folds.length === 0 ? (
                <tr>
                  <td
                    colSpan={8}
                    className="px-4 py-6 text-center text-muted text-sm"
                  >
                    No fold data available
                  </td>
                </tr>
              ) : (
                folds.map((fold, i) => (
                  <tr
                    key={i}
                    className={i % 2 === 0 ? "bg-white" : "bg-surface/50"}
                  >
                    <td className="px-4 py-3 font-mono tabular-nums text-ink">
                      {fold.fold ?? i + 1}
                    </td>
                    <td className="px-4 py-3 text-muted text-xs">
                      {fold.train_start && fold.train_end
                        ? `${fold.train_start} to ${fold.train_end}`
                        : "N/A"}
                    </td>
                    <td className="px-4 py-3 text-muted text-xs">
                      {fold.test_start && fold.test_end
                        ? `${fold.test_start} to ${fold.test_end}`
                        : "N/A"}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums">
                      {fold.total_trades ?? "N/A"}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums">
                      {formatPct(fold.hit_rate, 1)}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums">
                      {fold.annualized_return != null
                        ? formatPct(fold.annualized_return, 2)
                        : "N/A"}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums">
                      {fold.max_drawdown != null
                        ? formatPct(fold.max_drawdown, 2)
                        : "N/A"}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums">
                      {fold.sharpe != null
                        ? Number(fold.sharpe).toFixed(2)
                        : "N/A"}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Per-Token Lead-Lag Cards */}
      {tokenEntries.length > 0 && (
        <div className="mb-10">
          <h2 className="text-xl font-semibold text-ink mb-6">
            Per-Token Lead-Lag Measurements
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {tokenEntries.map(([sym, d]) => (
              <div
                key={sym}
                className="border border-border rounded-xl p-6 hover:shadow-sm transition-shadow"
              >
                <div className="font-mono font-bold text-lg text-ink mb-4 uppercase">
                  {sym}
                </div>
                <div className="space-y-3">
                  <div className="flex justify-between items-center">
                    <span className="text-xs text-muted">KOL to Social Lag</span>
                    <span className="font-mono text-sm text-signal font-medium">
                      {formatDays(d.lag_KS_median_days, 1)}
                    </span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-xs text-muted">Social to Price Lag</span>
                    <span className="font-mono text-sm text-ink font-medium">
                      {formatDays(d.lag_SP_median_days, 1)}
                    </span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-xs text-muted">Cascade Validity</span>
                    <span className="font-mono text-sm text-muted">
                      {formatPct(d.cascade_validity_rate, 1)}
                    </span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-xs text-muted">Event Count</span>
                    <span className="font-mono text-sm text-muted">
                      {d.event_count != null ? String(d.event_count) : "N/A"}
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Lead-Lag Bar Chart */}
      {barData.length > 0 && (
        <div className="bg-white border border-border rounded-xl p-6 mb-10">
          <h2 className="text-xl font-semibold text-ink mb-4">
            Lead-Lag Distribution by Token
          </h2>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart
              data={barData}
              margin={{ top: 5, right: 20, bottom: 5, left: 20 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
              <XAxis dataKey="token" tick={{ fontSize: 11 }} stroke="#e5e7eb" />
              <YAxis
                tick={{ fontSize: 11 }}
                stroke="#e5e7eb"
                label={{
                  value: "Days",
                  angle: -90,
                  position: "insideLeft",
                  fontSize: 11,
                  fill: "#6b7280",
                }}
              />
              <Tooltip
                contentStyle={{
                  border: "1px solid #e5e7eb",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
                formatter={(v) => [Number(v).toFixed(1) + "d"]}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Bar
                dataKey="KS"
                name="KOL to Social"
                fill="#d1fae5"
                stackId="a"
              />
              <Bar
                dataKey="SP"
                name="Social to Price"
                fill="#10b981"
                stackId="a"
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Live Signal Panel (Python backend) */}
      <div className="mb-10">
        <h2 className="text-xl font-semibold text-ink mb-4">
          Live Signal Engine
        </h2>
        {liveData?.error && (
          <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 mb-4 text-sm text-amber-900">
            <span className="font-mono">Python backend: </span>
            {liveData.error}. Start with{" "}
            <code className="bg-amber-100 px-1 rounded">
              python -m pulselead.serve
            </code>{" "}
            in packages/pulselead.
          </div>
        )}
        {liveData && !liveData.error && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
            <div className="border border-border rounded-xl p-5 bg-surface">
              <div className="text-xs text-muted uppercase tracking-wide mb-1">
                Market Regime
              </div>
              <div className="text-2xl font-bold font-mono text-ink">
                {liveData.regime?.regime ?? "N/A"}
              </div>
            </div>
            <div className="border border-border rounded-xl p-5 bg-surface">
              <div className="text-xs text-muted uppercase tracking-wide mb-1">
                Fear &amp; Greed
              </div>
              <div className="text-2xl font-bold font-mono text-ink">
                {liveData.regime?.fg_value != null
                  ? String(Math.round(liveData.regime.fg_value))
                  : "N/A"}
              </div>
            </div>
            <div className="border border-border rounded-xl p-5 bg-surface">
              <div className="text-xs text-muted uppercase tracking-wide mb-1">
                BTC Dominance
              </div>
              <div className="text-2xl font-bold font-mono text-ink">
                {liveData.regime?.btc_dominance != null
                  ? liveData.regime.btc_dominance.toFixed(1) + "%"
                  : "N/A"}
              </div>
            </div>
          </div>
        )}
        {liveData &&
          !liveData.error &&
          liveData.signals?.active_signals != null && (
            <div className="border border-border rounded-xl overflow-hidden">
              <div className="px-4 py-3 bg-surface text-xs text-muted uppercase tracking-wide">
                Active Signals (
                {liveData.signals.active_signals.length ?? 0} firing,{" "}
                {liveData.signals.suppressed_count ?? 0} suppressed)
              </div>
              {liveData.signals.active_signals.length === 0 ? (
                <div className="px-4 py-6 text-sm text-muted text-center">
                  No active signals right now. System is scanning.
                </div>
              ) : (
                <table className="w-full text-sm">
                  <thead className="bg-surface/50">
                    <tr>
                      {[
                        "Token",
                        "K_roc",
                        "S_roc",
                        "P_ret",
                        "Confidence",
                        "Alloc %",
                        "Surfaces",
                      ].map((h) => (
                        <th
                          key={h}
                          className="px-4 py-2 text-left text-xs text-muted"
                        >
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {liveData.signals.active_signals.map((sig, i) => (
                      <tr
                        key={i}
                        className={i % 2 === 0 ? "bg-white" : "bg-surface/30"}
                      >
                        <td className="px-4 py-2 font-mono font-bold text-ink">
                          {sig.token}
                        </td>
                        <td className="px-4 py-2 font-mono tabular-nums">
                          {sig.K_roc?.toFixed(2) ?? "N/A"}
                        </td>
                        <td className="px-4 py-2 font-mono tabular-nums">
                          {sig.S_roc?.toFixed(2) ?? "N/A"}
                        </td>
                        <td className="px-4 py-2 font-mono tabular-nums">
                          {sig.P_ret_24h != null
                            ? (sig.P_ret_24h * 100).toFixed(2) + "%"
                            : "N/A"}
                        </td>
                        <td className="px-4 py-2 font-mono">
                          {sig.confidence ?? "N/A"}
                        </td>
                        <td className="px-4 py-2 font-mono tabular-nums">
                          {sig.allocation_pct != null
                            ? (sig.allocation_pct * 100).toFixed(1) + "%"
                            : "N/A"}
                        </td>
                        <td className="px-4 py-2 text-xs text-muted">
                          {sig.surfaces_fired?.join(", ") ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}
      </div>

      {/* StrategySpec JSON Viewer */}
      <div className="mb-10">
        <h2 className="text-xl font-semibold text-ink mb-4">
          Strategy Specification
        </h2>
        <pre className="bg-surface border border-border rounded-xl p-6 overflow-x-auto text-xs font-mono text-ink leading-relaxed">
          {JSON.stringify(strategySpec, null, 2)}
        </pre>
      </div>
    </div>
  );
}
