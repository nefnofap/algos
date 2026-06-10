"""analysis.py — reporting + robustness for the LVN backtests (SPEC sec.10/13/14).

  * summarize / by_setup / by_year / by_session  — performance breakdowns
  * monte_carlo                                  — trade-order bootstrap
  * walk_forward                                 — out-of-sample param selection
  * cscv_pbo                                     — Probability of Backtest Overfitting

Self-contained (numpy/pandas only) so the LVN backtest folder needs no external
package. Mirrors the teaching engine in 05-Resources/backtest_engine.
"""
from __future__ import annotations
from itertools import combinations
import math
import numpy as np
import pandas as pd


def summarize(trades: pd.DataFrame, eq: pd.Series) -> dict:
    if trades is None or len(trades) == 0:
        return {"n": 0}
    pnl = trades["pnl"].to_numpy(float)
    gw = pnl[pnl > 0].sum(); gl = -pnl[pnl < 0].sum()
    peak = eq.cummax(); mdd = float((eq / peak - 1).min())
    return dict(n=len(trades), win=float((pnl > 0).mean()),
                pf=float(gw / gl) if gl > 0 else float("inf"),
                avgR=float(np.nanmean(trades["R"])),
                ret=float(eq.iloc[-1] / eq.iloc[0] - 1), maxDD=mdd)


def _agg(g):
    return pd.Series(dict(n=len(g), win=(g["pnl"] > 0).mean(),
                          avgR=g["R"].mean(), pnl=g["pnl"].sum()))


def by_setup(trades):
    return trades.groupby("setup").apply(_agg).round(3) if len(trades) else pd.DataFrame()


def by_year(trades):
    if not len(trades): return pd.DataFrame()
    t = trades.copy(); t["year"] = pd.to_datetime(t["t_exit"]).dt.year
    return t.groupby("year").apply(_agg).round(3)


def by_session(trades):
    """Bucket by entry hour: Asian / London / NY (index-timezone dependent)."""
    if not len(trades): return pd.DataFrame()
    t = trades.copy(); hr = pd.to_datetime(t["t_entry"]).dt.hour
    def b(h): return "asian" if h < 8 else ("london" if h < 13 else "ny")
    t["session"] = hr.map(b)
    return t.groupby("session").apply(_agg).round(3)


def monte_carlo(trades, risk_frac=0.002, n_sims=10_000, seed=7):
    """Bootstrap the per-trade R sequence to test robustness to trade ORDER.
    Equity mult per trade ~ (1 + R * risk_frac). Reports the distribution of
    terminal return and max drawdown, and P(profit)."""
    if trades is None or len(trades) < 5:
        return {"error": "need >=5 trades"}
    R = trades["R"].dropna().to_numpy()
    rng = np.random.default_rng(seed)
    rets, mdds = [], []
    for _ in range(n_sims):
        seq = rng.choice(R, size=len(R), replace=True)
        eq = np.cumprod(1 + seq * risk_frac)
        rets.append(eq[-1] - 1)
        peak = np.maximum.accumulate(eq)
        mdds.append((eq / peak - 1).min())
    rets = np.array(rets); mdds = np.array(mdds)
    return dict(median_return=float(np.median(rets)),
                p05_return=float(np.percentile(rets, 5)),
                p95_return=float(np.percentile(rets, 95)),
                prob_profit=float((rets > 0).mean()),
                median_maxDD=float(np.median(mdds)),
                worst_maxDD=float(np.percentile(mdds, 5)))


def walk_forward(df, run_fn, score_fn, param_grid, n_windows=5):
    """Anchored walk-forward: pick best params on each train window, score the
    next unseen window. run_fn(df, params)->(trades,eq); score_fn(trades,eq)->float."""
    n = len(df); win = n // n_windows; out = []
    for wdw in range(1, n_windows):
        train = df.iloc[: wdw * win]
        test = df.iloc[wdw * win: (wdw + 1) * win if wdw < n_windows - 1 else n]
        best, best_s = None, -1e18
        for params in param_grid:
            t, e = run_fn(train, params); s = score_fn(t, e)
            if s > best_s:
                best_s, best = s, params
        t, e = run_fn(test, best)
        out.append(dict(window=wdw, best=best, train=round(best_s, 3),
                        oos=round(score_fn(t, e), 3)))
    return out


def cscv_pbo(perf: np.ndarray) -> float:
    """Probability of Backtest Overfitting (Bailey et al. CSCV). perf shape
    (S_blocks, N_configs); returns P(in-sample-best is below-median OOS)."""
    S, N = perf.shape; half = S // 2; logits = []
    for is_b in combinations(range(S), half):
        m = np.zeros(S, bool); m[list(is_b)] = True
        IS = perf[m].mean(0); OOS = perf[~m].mean(0)
        best = int(np.argmax(IS))
        rank = (np.argsort(np.argsort(OOS))[best] + 1) / (N + 1)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(math.log(rank / (1 - rank)))
    return float((np.array(logits) <= 0).mean())
