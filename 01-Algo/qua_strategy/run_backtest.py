"""Run the QML port on real gold data and report the standard metric set.

    python -m qua_strategy.run_backtest                       # XAU 1h, 2018->end
    python -m qua_strategy.run_backtest --start 2010-01-01 --tf 1h

Data defaults to the 5m gold export resampled to 1h (QML has no fixed Pine TF;
1h is a sensible structural timeframe for the model on gold).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python -m qua_strategy.run_backtest` from inside 01-Algo.
_ALGO_ROOT = Path(__file__).resolve().parent.parent
if str(_ALGO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ALGO_ROOT))

from backtests_all.data import load_ohlcv, resample          # noqa: E402
from backtests_all import report                             # noqa: E402
from qua_strategy.strategy import QMLParams, backtest        # noqa: E402

DEFAULT_DATA = _ALGO_ROOT / "summarized results" / "data" / "XAUUSD_5m.csv"


def run(data: str, tf: str, start: str | None, end: str | None,
        risk_pct: float, out_dir: Path | None = None):
    df = load_ohlcv(data, start=start, end=end)
    if tf not in ("5m", "5min"):
        df = resample(df, tf.replace("m", "min") if tf.endswith("m") else tf)
    p = QMLParams(risk_pct=risk_pct)
    trades, returns, equity = backtest(df, p)

    span_days = (df.index[-1] - df.index[0]).days if len(df) else 0
    years = span_days / 365.25 if span_days else None
    window = f"{df.index[0].date()}..{df.index[-1].date()}" if len(df) else "empty"
    r_mults = [t.r_multiple for t in trades]
    res = report.summarize_trades("qua (QML)", tf, window, returns,
                                  risk_pct=risk_pct, years=years,
                                  note=f"risk={risk_pct:.2%}/trade")

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        import csv
        with (out_dir / "qua_trades.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["entry_ts", "exit_ts", "side", "entry", "sl", "tp",
                        "exit", "reason", "r"])
            for t in trades:
                w.writerow([t.entry_ts, t.exit_ts, t.side, f"{t.entry_px:.4f}",
                            f"{t.sl:.4f}", f"{t.tp:.4f}", f"{t.exit_px:.4f}",
                            t.exit_reason, f"{t.r_multiple:.4f}"])
        equity.to_csv(out_dir / "qua_equity.csv", header=["equity"])
        report.write_json([res], out_dir / "result.json")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="QML port backtest on gold")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--tf", default="1h")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--risk-pct", type=float, default=0.01)
    ap.add_argument("--output", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args(argv)

    res = run(args.data, args.tf, args.start, args.end, args.risk_pct,
              Path(args.output))
    print()
    report.print_table([res])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
