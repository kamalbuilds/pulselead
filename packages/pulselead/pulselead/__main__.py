"""
`python -m pulselead <signal|backtest|validate>` -> the CLI subcommand dispatcher.
(`python -m pulselead.run` runs the full orchestrated pipeline directly.)
"""
from pulselead.cli import main

if __name__ == "__main__":
    main()
