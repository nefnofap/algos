"""run_v3.py — full report for LVN v3 (SPEC sec.10/13/14).

Per-instrument summary + pooled breakdowns by setup / year / session +
Monte-Carlo robustness + walk-forward (OOS) + CPCV PBO.

Run:  py -3.11 run_v3.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import data_loader, strategy_v3 as s3, analysis

INSTR = {"GC=F": (0.10, 0.05), "ES=F": (0.25, 0.10), "NQ=F": (0.50, 0.10),
         "CL=F": (0.02, 0.02), "SPY": (0.02, 0.01)}


def main():
    pooled = []
    print(f"{'TKR':<6}{'n':>5}{'win%':>7}{'PF':>7}{'avgR':>7}{'ret%':>8}{'maxDD%':>8}")
    print("-" * 48)
    eqs = {}
    for tk, (slip, comm) in INSTR.items():
        df = data_loader.load(tk, "5m", "60d")
        t, e = s3.run(df, s3.ParamsV3(slippage_pts=slip, commission_pts=comm))
        eqs[tk] = e
        s = analysis.summarize(t, e)
        if s["n"]:
            print(f"{tk:<6}{s['n']:>5}{s['win']*100:>6.1f}{s['pf']:>7.2f}"
                  f"{s['avgR']:>7.2f}{s['ret']*100:>8.1f}{s['maxDD']*100:>8.1f}")
        else:
            print(f"{tk:<6}{'0':>5}  (no trades)")
        if len(t):
            t = t.copy(); t["tkr"] = tk; pooled.append(t)
    pooled = pd.concat(pooled) if pooled else pd.DataFrame()

    print("\n=== BY SETUP (pooled) ==="); print(analysis.by_setup(pooled))
    print("\n=== BY YEAR (pooled) ==="); print(analysis.by_year(pooled))
    print("\n=== BY SESSION (pooled, entry-hour buckets) ==="); print(analysis.by_session(pooled))

    print("\n=== MONTE-CARLO (pooled trade-order bootstrap, 0.2%/trade) ===")
    mc = analysis.monte_carlo(pooled, risk_frac=0.002, n_sims=10000)
    for k, val in mc.items():
        print(f"  {k:16s} {val:+.4f}" if isinstance(val, float) else f"  {k}: {val}")

    # ---- walk-forward + PBO on GC=F over a small grid ----
    df = data_loader.load("GC=F", "5m", "60d")
    grid = [dict(min_score=m, rr_fade=rr) for m in (1, 2, 3) for rr in (1.5, 2.0)]
    def run_fn(d, prm): return s3.run(d, s3.ParamsV3(slippage_pts=0.1, commission_pts=0.05, **prm))
    def score_fn(t, e): s = analysis.summarize(t, e); return s.get("ret", -1) if s.get("n") else -1
    print("\n=== WALK-FORWARD (GC=F, grid over min_score x rr_fade) ===")
    for wf in analysis.walk_forward(df, run_fn, score_fn, grid, n_windows=5):
        print(f"  win{wf['window']}: best={wf['best']} train_ret={wf['train']} OOS_ret={wf['oos']}")

    print("\n=== PBO (CSCV, GC=F, same grid) ===")
    eqs_g = [run_fn(df, prm)[1] for prm in grid]
    rr = [e.pct_change().fillna(0).to_numpy() for e in eqs_g]
    L = min(len(x) for x in rr); B = 8; bl = L // B
    perf = np.array([[rr[ci][b*bl:(b+1)*bl].mean() for ci in range(len(grid))] for b in range(B)])
    print(f"  PBO = {analysis.cscv_pbo(perf):.3f}  (prob in-sample-best config is below-median OOS)")


if __name__ == "__main__":
    main()
