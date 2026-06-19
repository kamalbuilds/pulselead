import ReportClient from "./ReportClient";

export default function ReportPage() {
  return (
    <main className="min-h-screen bg-white">
      <div className="max-w-7xl mx-auto px-6 lg:px-8 py-16">
        <div className="mb-12">
          <h1 className="text-3xl font-semibold text-ink mb-2">
            Walk-Forward Validation Report
          </h1>
          <p className="text-muted font-mono text-sm">
            PulseLead &middot; KOL Lead-Lag Strategy Skill
          </p>
        </div>
        <ReportClient />
      </div>
    </main>
  );
}
