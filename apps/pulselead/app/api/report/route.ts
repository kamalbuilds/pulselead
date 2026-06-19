import { NextResponse } from "next/server";
import fs from "fs";
import path from "path";

export async function GET() {
  try {
    // Use PULSELEAD_PKG_DIR env var for production correctness (relative path
    // breaks when the Next.js server is not started from the monorepo root).
    // Falls back to the monorepo-relative path for local dev convenience.
    const pkgDir =
      process.env.PULSELEAD_PKG_DIR ||
      path.resolve(process.cwd(), "../../packages/pulselead");

    const validationPath = path.join(pkgDir, "validation_report.json");
    const specPath = path.join(pkgDir, "strategy_spec.json");
    const mdPath = path.join(pkgDir, "BACKTEST-REPORT.md");

    if (!fs.existsSync(validationPath)) {
      return NextResponse.json(
        {
          error: `validation_report.json not found at ${validationPath}. Set PULSELEAD_PKG_DIR env var to the absolute path of packages/pulselead, or run the backtest first.`,
        },
        { status: 404 }
      );
    }

    const validationReport = JSON.parse(
      fs.readFileSync(validationPath, "utf-8")
    );

    const strategySpec = fs.existsSync(specPath)
      ? JSON.parse(fs.readFileSync(specPath, "utf-8"))
      : {};

    const backtestMd = fs.existsSync(mdPath)
      ? fs.readFileSync(mdPath, "utf-8")
      : "";

    return NextResponse.json({ validationReport, strategySpec, backtestMd });
  } catch (err) {
    return NextResponse.json({ error: String(err) }, { status: 500 });
  }
}
