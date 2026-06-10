"""Performance metrics for the LVN backtest.

Computes the feasible subset of SPEC sec.13/14 from a single backtest run.
DSR / PBO / CPCV require a multi-config trial set (a parameter grid + purged
CV harness) and are NOT computed here — see run notes.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

BARS_PER_YEAR_5M = 252 * 24 * 12  # rough, 24h futures


def _phi(x):  # standard normal CDF
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute(trades: pd.DataFrame, eq: pd.Series, years: float) -> dict:
    m = {"trades": 0}
    if trades is None or len(trades) == 0:
        return m
    n = len(trades)
    pnl = trades["pnl"].to_numpy(float)
    R = trades["R"].to_numpy(float)
    eq_before = trades["equity"].to_numpy(float) - pnl
    r = np.divide(pnl, eq_before, out=np.zeros_like(pnl), where=eq_before > 0)

    gw = pnl[pnl > 0].sum()
    gl = -pnl[pnl < 0].sum()
    sr = r.mean() / r.std(ddof=1) if n > 1 and r.std(ddof=1) > 0 else 0.0
    tpy = n / years if years > 0 else float(n)
    dn = r[r < 0]
    dstd = dn.std(ddof=1) if len(dn) > 1 else 0.0

    peak = eq.cummax()
    dd = eq / peak - 1.0
    maxdd = float(dd.min())
    tot = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else np.nan

    sk = float(pd.Series(r).skew())
    ku = float(pd.Series(r).kurt())          # excess kurtosis
    denom = math.sqrt(max(1e-12, 1.0 - sk * sr + ((ku + 2.0) / 4.0) * sr ** 2))
    psr = _phi((sr * math.sqrt(max(n - 1, 1))) / denom) if sr != 0 else 0.5

    def _split(mask):
        s = trades[mask]
        return dict(n=int(len(s)),
                    win=float((s["pnl"] > 0).mean()) if len(s) else np.nan,
                    avgR=float(s["R"].mean()) if len(s) else np.nan)

    m.update({
        "trades": n,
        "win_rate": float((pnl > 0).mean()),
        "profit_factor": float(gw / gl) if gl > 0 else float("inf"),
        "avg_R": float(np.nanmean(R)),
        "expectancy_R": float(np.nanmean(R)),
        "total_return_pct": tot * 100,
        "CAGR_pct": cagr * 100 if cagr == cagr else np.nan,
        "max_drawdown_pct": maxdd * 100,
        "sharpe_ann": sr * math.sqrt(tpy),
        "sortino_ann": (r.mean() / dstd * math.sqrt(tpy)) if dstd > 0 else np.nan,
        "calmar": (cagr / abs(maxdd)) if maxdd < 0 else np.nan,
        "skew": sk,
        "excess_kurtosis": ku,
        "PSR_vs0": psr,
        "DSR": None, "PBO": None, "CPCV": None,   # need multi-trial harness
        "trades_per_year": tpy,
        "long": _split(trades["side"] == "long"),
        "short": _split(trades["side"] == "short"),
        "bounce": _split(trades["setup"] == "bounce"),
        "reclaim": _split(trades["setup"] == "reclaim"),
        "final_equity": float(eq.iloc[-1]),
    })
    return m
