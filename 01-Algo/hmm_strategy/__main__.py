"""CLI entry point: python -m hmm_strategy --config config.json"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hmm_strategy.config import Config
from hmm_strategy.backtest.runner import run_backtest, save_plot


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HMM regime strategy backtest")
    ap.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.json")),
        help="Path to JSON config file (default: config.json next to this module)",
    )
    ap.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip saving the equity curve plot",
    )
    args = ap.parse_args(argv)

    config = Config.from_json(args.config)
    results = run_backtest(config)

    if not args.no_plot and config.save_plot:
        save_plot(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
