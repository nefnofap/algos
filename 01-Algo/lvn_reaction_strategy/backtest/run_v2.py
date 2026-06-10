"""Compare LVN v1 (breakout-only) vs v2 (regime-gated fade+breakout, volume-
confirmed) on the same cached data, per instrument.

Run:  py -3.11 run_v2.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import data_loader, strategy, strategy_v2

INSTR = {"GC=F": (0.10, 0.05), "ES=F": (0.25, 0.10), "NQ=F": (0.50, 0.10),
         "CL=F": (0.02, 0.02), "SPY": (0.02, 0.01)}


def stats(trades, eq):
    if trades is None or len(trades) == 0:
        return dict(n=0, win=np.nan, pf=np.nan, avgR=np.nan, ret=0.0, mdd=0.0)
    pnl = trades["pnl"].to_numpy(float)
    gw = pnl[pnl > 0].sum(); gl = -pnl[pnl < 0].sum()
    peak = eq.cummax(); mdd = float((eq / peak - 1).min())
    return dict(n=len(trades), win=float((pnl > 0).mean()),
                pf=float(gw / gl) if gl > 0 else float("inf"),
                avgR=float(np.nanmean(trades["R"])),
                ret=float(eq.iloc[-1] / eq.iloc[0] - 1), mdd=mdd)


def fmt(s):
    if s["n"] == 0:
        return f"{'0':>6}{'':>7}{'':>7}{'':>7}{'':>8}{'':>8}"
    return (f"{s['n']:>6}{s['win']*100:>6.1f}{s['pf']:>7.2f}{s['avgR']:>7.2f}"
            f"{s['ret']*100:>8.1f}{s['mdd']*100:>8.1f}")


def main():
    print(f"{'':14}|{'  v1 (breakout-only)':^36}|{'  v2 (regime-gated)':^36}")
    print(f"{'TKR':<8}{'reg%R':>6}| {'n':>5}{'win':>6}{'PF':>7}{'avgR':>6}{'ret%':>8}{'mdd%':>7} "
          f"| {'n':>5}{'win':>6}{'PF':>7}{'avgR':>6}{'ret%':>8}{'mdd%':>7}")
    print("-" * 92)
    agg1 = []; agg2 = []
    for tk, (slip, comm) in INSTR.items():
        try:
            df = data_loader.load(tk, "5m", "60d")
        except Exception as e:
            print(f"{tk:<8} load failed: {e}"); continue
        reg = strategy_v2._regime(df, strategy_v2.ParamsV2())
        rrange = float((reg == "range").mean()) * 100
        t1, e1 = strategy.run(df, strategy.Params(slippage_pts=slip, commission_pts=comm))
        t2, e2 = strategy_v2.run(df, strategy_v2.ParamsV2(slippage_pts=slip, commission_pts=comm))
        s1, s2 = stats(t1, e1), stats(t2, e2)
        agg1.append(s1["ret"]); agg2.append(s2["ret"])
        print(f"{tk:<8}{rrange:>5.0f}%|{fmt(s1)} |{fmt(s2)}")
        if len(t2):
            t2.to_csv(f"../results/{tk.replace('=','_')}_5m_v2_trades.csv", index=False)
    print("-" * 92)
    print(f"mean total return   v1={np.mean(agg1)*100:+.1f}%   v2={np.mean(agg2)*100:+.1f}%")
    # setup-type breakdown for v2 across all instruments
    print("\nv2 setup mix (last instrument run shown per-file in ../results/*_v2_trades.csv)")


if __name__ == "__main__":
    main()
