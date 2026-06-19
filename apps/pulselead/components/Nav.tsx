import Link from "next/link";

export default function Nav() {
  return (
    <nav className="sticky top-0 z-50 bg-white/90 backdrop-blur border-b border-border py-4">
      <div className="max-w-7xl mx-auto px-6 flex items-center justify-between">
        <Link
          href="/"
          className="font-bold text-lg text-ink hover:text-signal transition-colors"
        >
          PulseLead
        </Link>
        <div className="flex items-center gap-6">
          <Link
            href="/#skill"
            className="text-sm text-muted hover:text-signal transition-colors"
          >
            View Skill
          </Link>
          <Link
            href="/report"
            className="text-sm text-ink font-medium hover:text-signal transition-colors"
          >
            Report
          </Link>
        </div>
      </div>
    </nav>
  );
}
