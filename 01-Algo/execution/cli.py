"""
Execution CLI.

    python -m execution.cli run --strategy orb --broker paper \
        --symbol XAU --data path/to/XAU_5m_data.csv --replay --risk-pct 0.0015

Defaults to --broker paper (safe; no credentials). cTrader requires execution/.env
to be filled (see .env.example) and points at a DEMO account only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import EngineConfig
from .risk import RiskConfig
from .engine import ExecutionEngine
from .feeds.csv_feed import CSVFeed
from .adapters import make_adapter


def _build_broker(name: str, equity: float, value_per_point: float, symbol: str):
    if name == "paper":
        from .brokers.paper import PaperBroker
        return PaperBroker(starting_equity=equity, value_per_point=value_per_point)
    if name == "ctrader":
        from .brokers.ctrader import CTraderClient
        client = CTraderClient(symbol=symbol)
        client.connect()
        return client
    raise ValueError(f"unknown broker {name!r}")


def cmd_run(args) -> int:
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"data file not found: {data_path}", file=sys.stderr)
        return 2

    risk = RiskConfig(
        risk_per_trade_pct=args.risk_pct,
        max_concurrent_positions=args.max_positions,
        session_loss_limit_pct=args.session_loss_limit,
        contract_value_per_point=args.value_per_point,
    )
    cfg = EngineConfig(
        strategy=args.strategy, symbol=args.symbol, broker=args.broker,
        starting_equity=args.equity, window_size=args.window,
        value_per_point=args.value_per_point, risk=risk,
        journal_path=args.journal,
    )

    adapter = make_adapter(args.strategy, symbol=args.symbol,
                           **({"preset": args.preset} if args.strategy == "orb" else {}))
    broker = _build_broker(args.broker, args.equity, args.value_per_point, args.symbol)

    if args.broker == "ctrader" and not adapter.tradeable:
        print(f"REFUSING: strategy '{adapter.name}' is flagged non-tradeable; "
              f"will not route live orders. Use --broker paper to observe.",
              file=sys.stderr)
        return 3

    feed = CSVFeed(data_path, symbol=args.symbol, replay=args.replay,
                   poll_seconds=args.poll_seconds, max_polls=args.max_polls)
    engine = ExecutionEngine(cfg, adapter, broker)

    print(f"Running {args.strategy} on {args.symbol} via {args.broker} "
          f"({'replay' if args.replay else 'live-poll'}), "
          f"risk={args.risk_pct:.4%}/trade, tradeable={adapter.tradeable}")
    summary = engine.run(feed.poll())

    print("\n=== session summary ===")
    for k, v in summary.items():
        print(f"  {k:18s}: {v}")
    if args.journal:
        print(f"\njournal written to {args.journal}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="execution",
                                 description="01-Algo execution engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a strategy through the engine")
    r.add_argument("--strategy", required=True,
                   choices=["orb", "trend", "hodlod", "ml"])
    r.add_argument("--broker", default="paper", choices=["paper", "ctrader"])
    r.add_argument("--symbol", default="XAU")
    r.add_argument("--data", required=True, help="CSV path (Date;O;H;L;C;V)")
    r.add_argument("--preset", default="v2t", help="ORB preset (orb only)")
    r.add_argument("--equity", type=float, default=100_000.0)
    r.add_argument("--risk-pct", type=float, default=0.0015,
                   help="fraction of equity risked per trade (default 0.15%%)")
    r.add_argument("--max-positions", type=int, default=3)
    r.add_argument("--session-loss-limit", type=float, default=0.006,
                   help="halt new entries after this session loss fraction")
    r.add_argument("--value-per-point", type=float, default=1.0)
    r.add_argument("--window", type=int, default=600)
    r.add_argument("--replay", action="store_true",
                   help="replay the whole file once (default: live-poll)")
    r.add_argument("--poll-seconds", type=float, default=5.0)
    r.add_argument("--max-polls", type=int, default=None)
    r.add_argument("--journal", default=None, help="write session journal JSON here")
    r.set_defaults(func=cmd_run)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
