"""Monte Carlo (trade bootstrap + return block bootstrap), stress tests,
and market-regime attribution."""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from eval_data import load_real

INIT = 100_000.0
RNG = np.random.default_rng(7)


def mc_trade_bootstrap(trades_csv, n=10_000):
    tr = pd.read_csv(trades_csv)
    if "net_pnl" not in tr or len(tr) == 0:
        return None
    pnl = tr["net_pnl"].values
    finals, maxdds = [], []
    for _ in range(n):
        samp = RNG.choice(pnl, size=len(pnl), replace=True)
        eq = INIT + np.cumsum(samp)
        finals.append(eq[-1])
        peak = np.maximum.accumulate(eq)
        maxdds.append(((eq - peak) / peak).min())
    finals = np.array(finals); maxdds = np.array(maxdds)
    ret = finals / INIT - 1
    return dict(
        mean_return=float(ret.mean()), median_return=float(np.median(ret)),
        p05_return=float(np.percentile(ret, 5)), p95_return=float(np.percentile(ret, 95)),
        prob_loss=float((ret < 0).mean()),
        median_maxdd=float(np.median(maxdds)), p95_maxdd=float(np.percentile(maxdds, 5)),
        worst_maxdd=float(maxdds.min()))


def regime_attribution(signals_csv, equity_csv):
    df = pd.read_csv(signals_csv, index_col=0, parse_dates=True)
    eq = pd.read_csv(equity_csv, index_col=0, parse_dates=True)["equity"]
    r = eq.pct_change().reindex(df.index)
    data = load_real()
    spx = data["spx"].reindex(df.index)
    vix = df["vix"]
    # regime defs
    spx_ma200 = spx.rolling(200).mean()
    bull = spx > spx_ma200
    bear = ~bull
    hi_vol = vix > 25
    lo_vol = vix <= 15
    # trend vs range: 20d ADX-like via rolling abs drift / range
    ret20 = spx.pct_change(20).abs()
    trending = ret20 > ret20.median()
    ranging = ~trending
    out = {}
    def stat(mask, name):
        rr = r[mask].dropna()
        if len(rr) < 5:
            out[name] = dict(days=int(mask.sum()), ann_ret=None, sharpe=None)
            return
        sr = rr.mean()/rr.std()*np.sqrt(252) if rr.std() > 0 else 0.0
        out[name] = dict(days=int(len(rr)), ann_ret=float(rr.mean()*252),
                         sharpe=float(sr), total_ret=float((1+rr).prod()-1))
    stat(bull, "bull"); stat(bear, "bear")
    stat(hi_vol, "high_vol"); stat(lo_vol, "low_vol")
    stat(trending, "trending"); stat(ranging, "range_bound")
    return out


def stress_windows(signals_csv, equity_csv):
    eq = pd.read_csv(equity_csv, index_col=0, parse_dates=True)["equity"]
    r = eq.pct_change()
    windows = {
        "COVID_crash_2020Q1": ("2020-02-15", "2020-04-15"),
        "2022_bear": ("2022-01-01", "2022-10-15"),
        "Aug2024_vol_spike": ("2024-07-25", "2024-08-15"),
        "2023_regional_banks": ("2023-03-01", "2023-04-01"),
    }
    out = {}
    for name, (s, e) in windows.items():
        seg = r.loc[s:e].dropna()
        if len(seg) < 2:
            out[name] = None; continue
        eqseg = eq.loc[s:e]
        peak = eqseg.cummax()
        dd = ((eqseg - peak)/peak).min()
        out[name] = dict(days=len(seg), total_ret=float(eqseg.iloc[-1]/eqseg.iloc[0]-1),
                         max_dd=float(dd), worst_day=float(seg.min()))
    return out


def main():
    res = {}
    for label in ("IS", "OOS", "FULL"):
        tcsv = os.path.join(HERE, f"trades_{label}.csv")
        if os.path.exists(tcsv):
            res[f"mc_{label}"] = mc_trade_bootstrap(tcsv)
    res["regime"] = regime_attribution(os.path.join(HERE, "signals_full.csv"),
                                       os.path.join(HERE, "equity_FULL.csv"))
    res["stress"] = stress_windows(os.path.join(HERE, "signals_full.csv"),
                                   os.path.join(HERE, "equity_FULL.csv"))
    json.dump(res, open(os.path.join(HERE, "robustness.json"), "w"), indent=2)

    print("=" * 60); print("  MONTE CARLO (10k trade bootstrap)"); print("=" * 60)
    for label in ("IS", "OOS", "FULL"):
        mc = res.get(f"mc_{label}")
        if mc:
            print(f"\n  [{label}]  median ret {mc['median_return']*100:+.1f}%  "
                  f"5-95% [{mc['p05_return']*100:+.1f}%, {mc['p95_return']*100:+.1f}%]  "
                  f"P(loss)={mc['prob_loss']*100:.1f}%  "
                  f"median maxDD {mc['median_maxdd']*100:.1f}%  worst {mc['worst_maxdd']*100:.1f}%")
    print("\n" + "=" * 60); print("  REGIME ATTRIBUTION (FULL)"); print("=" * 60)
    for k, v in res["regime"].items():
        if v and v.get("sharpe") is not None:
            print(f"  {k:14} days={v['days']:4}  annRet={v['ann_ret']*100:+7.1f}%  Sharpe={v['sharpe']:+.2f}")
        else:
            print(f"  {k:14} insufficient")
    print("\n" + "=" * 60); print("  STRESS WINDOWS"); print("=" * 60)
    for k, v in res["stress"].items():
        if v:
            print(f"  {k:22} ret={v['total_ret']*100:+7.1f}%  maxDD={v['max_dd']*100:+6.1f}%  worstDay={v['worst_day']*100:+.1f}%")
        else:
            print(f"  {k:22} no data")


if __name__ == "__main__":
    main()
