"""Run the A+ Liquidity port on real gold data.

    python -m liq_strategy.run_backtest                 # 15m chart / 1h HTF, 2020->
    python -m liq_strategy.run_backtest --session-shift -2

The broker CSV is not GMT; ``--session-shift`` (hours added to bar time to reach
the GMT session reference used by the Pine sessions) lets you calibrate the
London/NY windows to the feed. Default 0 treats the feed clock as the session
clock; the script also prints the share of trades landing in each session so the
shift can be sanity-checked.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_ALGO_ROOT = Path(__file__).resolve().parent.parent
if str(_ALGO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ALGO_ROOT))

from backtests_all.data import load_ohlcv, resample        # noqa: E402
from backtests_all import report                           # noqa: E402
from liq_strategy.strategy import LiqParams, backtest       # noqa: E402

DEFAULT_DATA = _ALGO_ROOT / "summarized results" / "data" / "XAUUSD_5m.csv"


def run(data: str, chart_tf: str, htf_tf: str, start: str | None,
        end: str | None, p: LiqParams, out_dir: Path | None = None):
    base = load_ohlcv(data, start=start, end=end)
    chart = resample(base, chart_tf.replace("m", "min") if chart_tf.endswith("m") else chart_tf)
    htf = resample(base, htf_tf.replace("m", "min") if htf_tf.endswith("m") else htf_tf)
    trades, returns, equity = backtest(chart, htf, p)

    span_days = (chart.index[-1] - chart.index[0]).days if len(chart) else 0
    years = span_days / 365.25 if span_days else None
    window = f"{chart.index[0].date()}..{chart.index[-1].date()}" if len(chart) else "empty"
    r_mults = [t.r_multiple for t in trades]
    res = report.summarize_trades("liq-strat (A+)", f"{chart_tf}/{htf_tf}",
                                  window, returns, risk_pct=p.risk_pct,
                                  years=years,
                                  note=f"risk={p.risk_pct:.2%}/trade shift={p.session_shift_hours:+.0f}h")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "liq_trades.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["entry_ts", "exit_ts", "side", "entry", "sl", "tp",
                        "reason", "r"])
            for t in trades:
                w.writerow([t.entry_ts, t.exit_ts, t.side, f"{t.entry_px:.4f}",
                            f"{t.sl:.4f}", f"{t.tp:.4f}", t.reason,
                            f"{t.r_multiple:.4f}"])
        equity.to_csv(out_dir / "liq_equity.csv", header=["equity"])
        report.write_json([res], out_dir / "result.json")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A+ Liquidity port backtest on gold")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--chart-tf", default="15m")
    ap.add_argument("--htf-tf", default="1h")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--risk-pct", type=float, default=0.02)
    ap.add_argument("--session-shift", type=float, default=0.0,
                    help="hours added to bar time to reach the GMT session reference")
    ap.add_argument("--output", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args(argv)

    p = LiqParams(risk_pct=args.risk_pct, session_shift_hours=args.session_shift)
    res = run(args.data, args.chart_tf, args.htf_tf, args.start, args.end, p,
              Path(args.output))
    print()
    report.print_table([res])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
