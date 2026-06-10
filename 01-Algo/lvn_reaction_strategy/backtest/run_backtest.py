"""Multi-instrument runner for the LVN Reaction Strategy backtest.

Usage:
  py -3.11 run_backtest.py                  # default 5m / 60d, futures + SPY
  py -3.11 run_backtest.py --interval 1h --period 730d
  py -3.11 run_backtest.py --refresh        # force re-download

Instruments use real exchange volume (futures/ETF) — spot FX/XAUUSD have no
centralized volume and are unsuitable for a volume-profile model.
"""
from __future__ import annotations
import argparse, json, os
import pandas as pd
import data_loader, strategy, metrics

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

# ticker -> (slippage_pts, commission_pts) rough realistic costs in PRICE units
INSTRUMENTS = {
    "GC=F": (0.10, 0.05),   # gold futures (closest to Jas's XAUUSD)
    "ES=F": (0.25, 0.10),   # S&P 500 futures
    "NQ=F": (0.50, 0.10),   # Nasdaq 100 futures
    "CL=F": (0.02, 0.02),   # WTI crude futures
    "SPY":  (0.02, 0.01),   # S&P 500 ETF (equity sanity check)
}


def fmt(x, nd=2):
    if x is None: return "  n/a"
    if isinstance(x, float):
        if x != x: return "  n/a"
        if x == float("inf"): return "  inf"
        return f"{x:.{nd}f}"
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--period", default="60d")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--tickers", nargs="*", default=list(INSTRUMENTS.keys()))
    args = ap.parse_args()

    summary = {}
    for tk in args.tickers:
        slip, comm = INSTRUMENTS.get(tk, (0.0, 0.0))
        try:
            df = data_loader.load(tk, args.interval, args.period, args.refresh)
        except Exception as e:
            print(f"[{tk}] load failed: {e}")
            continue
        years = max((df.index[-1] - df.index[0]).days / 365.25, 1e-6)
        p = strategy.Params(slippage_pts=slip, commission_pts=comm)
        trades, eq = strategy.run(df, p)
        m = metrics.compute(trades, eq, years)
        m["bars"] = len(df)
        m["span_days"] = (df.index[-1] - df.index[0]).days
        summary[tk] = m
        safe = tk.replace("=", "_")
        if len(trades):
            trades.to_csv(os.path.join(RESULTS, f"{safe}_{args.interval}_trades.csv"), index=False)
        eq.to_csv(os.path.join(RESULTS, f"{safe}_{args.interval}_equity.csv"))
        print(f"[{tk}] bars={len(df)} span={m['span_days']}d trades={m['trades']}")

    with open(os.path.join(RESULTS, f"summary_{args.interval}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    _print_table(summary, args)


def _print_table(summary, args):
    print("\n" + "=" * 110)
    print(f"LVN REACTION — multi-instrument backtest  ({args.interval} / {args.period})")
    print("=" * 110)
    hdr = f"{'TKR':<6}{'trades':>7}{'win%':>7}{'PF':>7}{'avgR':>7}{'ret%':>8}{'maxDD%':>8}{'Sharpe':>8}{'Sortino':>9}{'PSR':>7}{'L/S':>9}{'bnc/rcl':>10}"
    print(hdr); print("-" * 110)
    for tk, m in summary.items():
        if m.get("trades", 0) == 0:
            print(f"{tk:<6}{'0':>7}   (no trades)")
            continue
        ls = f"{m['long']['n']}/{m['short']['n']}"
        br = f"{m['bounce']['n']}/{m['reclaim']['n']}"
        print(f"{tk:<6}{m['trades']:>7}{fmt(m['win_rate']*100,1):>7}{fmt(m['profit_factor']):>7}"
              f"{fmt(m['avg_R']):>7}{fmt(m['total_return_pct'],1):>8}{fmt(m['max_drawdown_pct'],1):>8}"
              f"{fmt(m['sharpe_ann']):>8}{fmt(m['sortino_ann']):>9}{fmt(m['PSR_vs0']):>7}{ls:>9}{br:>10}")
    print("-" * 110)
    print("Notes: Sharpe/Sortino annualized from per-trade returns (short sample -> noisy).")
    print("       PSR vs SR*=0. DSR/PBO/CPCV require a param-grid trial harness (not in this run).")
    print("       Returns are per-instrument, independent $10k books, compounded, costs applied.")
    print("=" * 110)


if __name__ == "__main__":
    main()
