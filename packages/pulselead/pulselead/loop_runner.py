"""Entry point: python -m pulselead.loop — runs the signal refresh loop."""
from __future__ import annotations

import argparse
import logging


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="PULSELEAD signal refresh loop")
    parser.add_argument("--interval", type=int, default=3600, help="Cycle interval in seconds (default: 3600)")
    parser.add_argument("--max-runs", type=int, default=None, help="Stop after N cycles (default: unlimited)")
    args = parser.parse_args()

    from .loop import run_cycle, run_loop_stdlib, SHARED_LOOP

    if SHARED_LOOP:
        from shared.loop import run_loop, LoopConfig, CycleResult
        import logging as _log

        def _cycle_wrapper(loop_state: object) -> object:
            # D1 fix: pass loop_state.extra so btc_dom_history survives across cycles
            # and the BTC dominance downgrade branch in classify_regime fires correctly.
            extra: dict = getattr(loop_state, "extra", None) or {}
            result = run_cycle(extra)
            # Write btc_dom_history back to loop_state.extra so it persists
            if hasattr(loop_state, "extra"):
                loop_state.extra = extra
            return CycleResult(
                ok=result.get("ok", False),
                summary=str(result),
                metrics=result,
                fatal=False,
            )

        cfg = LoopConfig(
            domain="pulselead",
            interval_s=args.interval,
            max_runs=args.max_runs,
        )
        run_loop(_cycle_wrapper, cfg)
    else:
        run_loop_stdlib(
            cycle_fn=run_cycle,
            interval_s=args.interval,
            max_runs=args.max_runs,
        )


if __name__ == "__main__":
    main()
