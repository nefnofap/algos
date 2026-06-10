"""Run the SMO trend-following algo on real gold data (it ships only a synthetic
runner). Loads the shared gold CSV, resamples to the chosen TF, and drives the
existing ``BacktestEngine`` — no strategy code is changed here.

    python -m scripts.run_real_backtest               # XAU 1h, 2018->end
    python -m scripts.run_real_backtest --tf 4h --start 2010-01-01
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# trend_following_algo/ root on path (for `algorithm`/`backtest` imports), and
# 01-Algo root (for `backtests_all`).
_PKG_ROOT = Path(__file__).resolve().parent.parent
_ALGO_ROOT = _PKG_ROOT.parent
for pth in (str(_PKG_ROOT), str(_ALGO_ROOT)):
    if pth not in sys.path:
        sys.path.insert(0, pth)

from algorithm.main_algo import InstitutionalTrendAlgo      # noqa: E402
from backtest.engine import BacktestEngine                  # noqa: E402
from backtests_all.data import load_ohlcv, resample         # noqa: E402
from backtests_all import report                            # noqa: E402

DEFAULT_DATA = _ALGO_ROOT / "summarized results" / "data" / "XAUUSD_5m.csv"


# Indicator lookback the algo actually needs (Hull, ATR, volume-profile=100).
# Feeding a fixed-width tail window instead of the full growing history makes the
# walk O(n·W) instead of O(n^2) with identical signals for W >> those lookbacks.
TAIL_WINDOW = 400


def run(data: str, tf: str, start: str | None, end: str | None,
        out_dir: Path | None = None):
    df = load_ohlcv(data, start=start, end=end)
    if tf not in ("5m", "5min"):
        df = resample(df, tf.replace("m", "min") if tf.endswith("m") else tf)
    # The engine/algo read lowercase OHLCV columns, which the loader provides.

    algo = InstitutionalTrendAlgo()          # repo defaults: 1% risk, 10k equity
    mult = 1.0
    init = float(algo.account_balance)

    # Tail-windowed replica of BacktestEngine.run (linear-time). The algo tracks
    # its own position internally; we mirror entries/exits to record pnl exactly
    # as the engine does (direction * (exit-entry) * size * multiplier).
    trades: list[dict] = []
    open_trade: dict | None = None
    n = len(df)
    for i in range(algo.hull_period, n):
        lo = max(0, i - TAIL_WINDOW + 1)
        window = df.iloc[lo:i + 1]
        signal = algo.run_bar(window)
        price = float(df["close"].iloc[i]); ts = df.index[i]
        if signal.action == "ENTER":
            open_trade = {"direction": signal.direction,
                          "entry_price": signal.entry_price,
                          "entry_timestamp": ts, "stop_loss": signal.stop_loss,
                          "take_profit": signal.take_profit,
                          "position_size": signal.position_size}
        elif signal.action == "EXIT" and open_trade is not None:
            xp = signal.exit_price if signal.exit_price is not None else price
            d = open_trade["direction"]; e = open_trade["entry_price"]
            sz = open_trade["position_size"]
            pnl = (xp - e) * sz * mult if d == "long" else (e - xp) * sz * mult
            open_trade.update(exit_price=xp, exit_timestamp=ts, pnl=float(pnl),
                              exit_reason=signal.rationale)
            algo.account_balance += pnl
            trades.append(open_trade); open_trade = None
    if open_trade is not None:
        xp = float(df["close"].iloc[-1]); d = open_trade["direction"]
        e = open_trade["entry_price"]; sz = open_trade["position_size"]
        pnl = (xp - e) * sz * mult if d == "long" else (e - xp) * sz * mult
        open_trade.update(exit_price=xp, exit_timestamp=df.index[-1],
                          pnl=float(pnl), exit_reason="end of data")
        algo.account_balance += pnl
        trades.append(open_trade)

    returns, r_mults = [], []
    for t in trades:
        returns.append(t["pnl"] / init if init else 0.0)
        risk = abs(t["entry_price"] - t["stop_loss"]) * t["position_size"] * mult
        r_mults.append((t["pnl"] / risk) if risk > 0 else float("nan"))
    engine_trades = trades

    # Native return/DD from the realized-P&L equity curve (the algo sizes each
    # trade to 1% of its *running* balance, so compound(1%·R) would misstate it).
    pnls = [t["pnl"] for t in trades]
    eq = init + np.cumsum(pnls) if pnls else np.array([init], float)
    nat_ret = (eq[-1] - init) / init * 100.0 if init else 0.0
    peak = np.maximum.accumulate(eq)
    nat_dd = float(np.max((peak - eq) / np.where(peak == 0, 1, peak))) * 100.0

    span_days = (df.index[-1] - df.index[0]).days if len(df) else 0
    years = span_days / 365.25 if span_days else None
    window = f"{df.index[0].date()}..{df.index[-1].date()}" if len(df) else "empty"
    res = report.summarize_trades("trend (SMO)", tf, window, returns,
                                  risk_pct=0.01, years=years,
                                  native_return_pct=nat_ret,
                                  native_max_dd_pct=nat_dd,
                                  note="risk=1.00%/trade")

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "trend_trades.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["entry_ts", "exit_ts", "direction", "entry", "stop",
                        "tp", "size", "pnl", "reason"])
            for t in engine_trades:
                w.writerow([t["entry_timestamp"], t.get("exit_timestamp"),
                            t["direction"], t["entry_price"], t["stop_loss"],
                            t.get("take_profit"), t["position_size"],
                            f"{t['pnl']:.4f}", t.get("exit_reason", "")])
        report.write_json([res], out_dir / "result.json")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SMO trend-following on real gold")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--tf", default="4h",
                    help="bar timeframe; 4h keeps full range tractable (~5ms/bar)")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--output", default=str(_PKG_ROOT / "results_real"))
    args = ap.parse_args(argv)
    res = run(args.data, args.tf, args.start, args.end, Path(args.output))
    print()
    report.print_table([res])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
