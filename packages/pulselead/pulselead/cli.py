"""
pulselead/cli.py — CLI entry point.

Commands:
    python -m pulselead signal --universe BNB CAKE XVS [--output spec.json]
    python -m pulselead backtest --universe BNB CAKE [--lookback 365]
    python -m pulselead validate
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--universe", nargs="+", default=None, help="Token symbols (e.g. BNB CAKE XVS)")
    p.add_argument("--as-of", default=None, help="Signal date (YYYY-MM-DD, default: today)")
    p.add_argument("--lookback", type=int, default=365, help="Historical lookback in days")


def cmd_signal(args: argparse.Namespace) -> None:
    from .run import main, DEFAULT_UNIVERSE
    universe = None
    if args.universe:
        universe = {sym.upper(): DEFAULT_UNIVERSE.get(sym.upper(), 0) for sym in args.universe}
        universe = {k: v for k, v in universe.items() if v > 0}
        if not universe:
            print("ERROR: None of the specified symbols are in the universe. Valid symbols:", list(DEFAULT_UNIVERSE))
            sys.exit(1)

    result = main(
        universe=universe,
        as_of_date=getattr(args, "as_of", None),
        lookback_days=getattr(args, "lookback", 365),
        run_backtest=False,
    )
    spec = result.get("spec", {})
    output = getattr(args, "output", None)
    if output:
        Path(output).write_text(json.dumps(spec, indent=2, default=str), encoding="utf-8")
        print(f"StrategySpec written to {output}")
    else:
        print(json.dumps(spec, indent=2, default=str))


def cmd_backtest(args: argparse.Namespace) -> None:
    from .run import main, DEFAULT_UNIVERSE
    universe = None
    if args.universe:
        universe = {sym.upper(): DEFAULT_UNIVERSE.get(sym.upper(), 0) for sym in args.universe}
        universe = {k: v for k, v in universe.items() if v > 0}

    out = getattr(args, "output_dir", None)
    main(
        universe=universe,
        as_of_date=getattr(args, "as_of", None),
        lookback_days=getattr(args, "lookback", 365),
        run_backtest=True,
        output_dir=Path(out) if out else None,
    )


def cmd_validate(args: argparse.Namespace) -> None:
    report_path = Path(getattr(args, "report", "BACKTEST-REPORT.md"))
    pkg_dir = Path(__file__).parent.parent
    if not report_path.is_absolute():
        report_path = pkg_dir / report_path
    if not report_path.exists():
        print(f"ERROR: Report not found at {report_path}")
        print("Run 'python -m pulselead backtest' first to generate the report.")
        sys.exit(1)
    content = report_path.read_text(encoding="utf-8")
    print(f"Report found at {report_path}")
    print(f"Size: {len(content):,} bytes")
    print("\nFirst 500 chars:")
    print(content[:500])
    print("\n[OK] Report is readable and non-empty.")


def cmd_serve(args: argparse.Namespace) -> None:
    from .serve import main as serve_main
    port = getattr(args, "port", 8765)
    serve_main(port=int(port))


def cmd_loop(args: argparse.Namespace) -> None:
    from .loop_runner import main as loop_main
    import sys
    # Pass --interval and --max-runs via sys.argv reconstruction
    argv = []
    interval = getattr(args, "interval", 3600)
    max_runs = getattr(args, "max_runs", None)
    if interval:
        argv += ["--interval", str(interval)]
    if max_runs is not None:
        argv += ["--max-runs", str(max_runs)]
    sys.argv = ["pulselead.loop"] + argv
    loop_main()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="pulselead",
        description="PULSELEAD: KOL Lead-Lag Social Velocity Strategy Skill",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # signal subcommand
    sig_parser = subparsers.add_parser("signal", help="Generate active entry signals")
    _add_common_args(sig_parser)
    sig_parser.add_argument("--output", "-o", default=None, help="Write spec to JSON file")

    # backtest subcommand
    bt_parser = subparsers.add_parser("backtest", help="Run full walk-forward backtest")
    _add_common_args(bt_parser)
    bt_parser.add_argument("--output-dir", default=None, help="Directory for BACKTEST-REPORT.md + validation_report.json")

    # validate subcommand
    val_parser = subparsers.add_parser("validate", help="Validate committed BACKTEST-REPORT.md")
    val_parser.add_argument("--report", default="BACKTEST-REPORT.md", help="Path to report")

    # serve subcommand
    serve_parser = subparsers.add_parser("serve", help="Launch live signal API server (FastAPI)")
    serve_parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")

    # loop subcommand
    loop_parser = subparsers.add_parser("loop", help="Run signal refresh loop")
    loop_parser.add_argument("--interval", type=int, default=3600, help="Cycle interval in seconds")
    loop_parser.add_argument("--max-runs", type=int, default=None, help="Stop after N cycles")

    args = parser.parse_args()

    if args.command == "signal":
        cmd_signal(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "validate":
        cmd_validate(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "loop":
        cmd_loop(args)


if __name__ == "__main__":
    main()
