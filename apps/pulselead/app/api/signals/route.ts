import { NextResponse } from "next/server";

/**
 * Proxy route to the PULSELEAD Python backend.
 * Fetches live regime, fear-and-greed, and active signals from the FastAPI server.
 *
 * Configure the backend URL via NEXT_PUBLIC_PULSELEAD_API env var
 * (default: http://localhost:8000 for local dev).
 */
export async function GET() {
  const backendUrl =
    process.env.PULSELEAD_API_URL ||
    process.env.NEXT_PUBLIC_PULSELEAD_API ||
    "http://localhost:8000";

  const results: Record<string, unknown> = {
    regime: null,
    signals: null,
    spec: null,
    error: null,
    backend_url: backendUrl,
  };

  // Fetch regime
  try {
    const regimeRes = await fetch(`${backendUrl}/regime`, {
      signal: AbortSignal.timeout(5000),
    });
    if (regimeRes.ok) {
      results.regime = await regimeRes.json();
    } else {
      results.error = `regime endpoint returned ${regimeRes.status}`;
    }
  } catch (err) {
    results.error = `Python backend unreachable at ${backendUrl}: ${String(err)}`;
  }

  // Fetch active signals
  try {
    const signalRes = await fetch(`${backendUrl}/signal`, {
      signal: AbortSignal.timeout(5000),
    });
    if (signalRes.ok) {
      results.signals = await signalRes.json();
    }
  } catch {
    // Backend may not be running; surface this gracefully in the UI
  }

  // Fetch spec (latest strategy spec from the server cache)
  try {
    const specRes = await fetch(`${backendUrl}/spec`, {
      signal: AbortSignal.timeout(5000),
    });
    if (specRes.ok) {
      results.spec = await specRes.json();
    }
  } catch {
    // Non-fatal; report still renders from validation_report.json
  }

  return NextResponse.json(results);
}
