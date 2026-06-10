"""v3 PBO (CSCV), Monte Carlo, regime attribution, stress windows."""
from __future__ import annotations
import os, sys, json, itertools, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(__file__); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_data_v3 import load_v3
spec = importlib.util.spec_from_file_location("vtf3", os.path.join(ROOT, "volatility_trading_framework_v3.py"))
vtf3 = importlib.util.module_from_spec(spec); sys.modules["vtf3"] = vtf3; spec.loader.exec_module(vtf3)

INIT = 100_000.0
RNG = np.random.default_rng(7)
S, E = "2020-01-01", "2025-12-31"


def cfg_returns(data, ts_entry, base_frac, stop):
    sc = vtf3.SignalConfig(ts_contango=ts_entry)
    sig = vtf3.CausalSignals(sc).build(data)
    rc = vtf3.RiskConfig(base_fraction=base_frac, per_trade_stop=stop)
    res = vtf3.VolETPBacktest(rc, INIT).run(data.loc[S:E], sig.loc[S:E])
    return res.equity["equity"].pct_change().dropna()


def cscv_pbo(R, S_blocks=10):
    T = len(R); blocks = np.array_split(np.arange(T), S_blocks)
    combos = list(itertools.combinations(range(S_blocks), S_blocks // 2))
    def sharpe(x):
        sd = x.std(); return x.mean()/sd*np.sqrt(252) if sd > 0 else 0.0
    logits = []
    for isg in combos:
        ii = np.concatenate([blocks[g] for g in isg])
        oo = np.concatenate([blocks[g] for g in range(S_blocks) if g not in isg])
        n_star = R.iloc[ii].apply(sharpe).idxmax()
        rank = R.iloc[oo].apply(sharpe).rank(pct=True)[n_star]
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))
    return float((np.array(logits) <= 0).mean()), float(np.median(logits))


def mc(trades_csv, n=10_000):
    tr = pd.read_csv(trades_csv)
    if "net_pnl" not in tr or len(tr) == 0:
        return None
    pnl = tr["net_pnl"].values
    finals, dds = [], []
    for _ in range(n):
        s = RNG.choice(pnl, size=len(pnl), replace=True)
        eq = INIT + np.cumsum(s); finals.append(eq[-1])
        peak = np.maximum.accumulate(eq); dds.append(((eq-peak)/peak).min())
    finals = np.array(finals); dds = np.array(dds); ret = finals/INIT - 1
    return dict(median_return=float(np.median(ret)), p05=float(np.percentile(ret,5)),
                p95=float(np.percentile(ret,95)), prob_loss=float((ret<0).mean()),
                median_maxdd=float(np.median(dds)), worst_maxdd=float(dds.min()))


def regimes(data, sig):
    eq = pd.read_csv(os.path.join(HERE, "v3_equity_FULL.csv"), index_col=0, parse_dates=True)["equity"]
    r = eq.pct_change()
    idx = r.index
    spx = data["spx"].reindex(idx); vix = data["vix"].reindex(idx)
    bull = spx > spx.rolling(200).mean()
    masks = {"bull": bull, "bear": ~bull, "high_vol": vix > 25, "low_vol": vix <= 15,
             "trending": spx.pct_change(20).abs() > spx.pct_change(20).abs().median(),
             "range_bound": spx.pct_change(20).abs() <= spx.pct_change(20).abs().median()}
    out = {}
    for k, m in masks.items():
        rr = r[m].dropna()
        out[k] = (dict(days=int(len(rr)), ann_ret=float(rr.mean()*252),
                       sharpe=float(rr.mean()/rr.std()*np.sqrt(252)) if rr.std()>0 else 0.0)
                  if len(rr) > 5 else dict(days=int(len(rr)), ann_ret=None, sharpe=None))
    return out


def stress():
    eq = pd.read_csv(os.path.join(HERE, "v3_equity_FULL.csv"), index_col=0, parse_dates=True)["equity"]
    r = eq.pct_change()
    win = {"COVID_2020Q1": ("2020-02-15","2020-04-15"), "2022_bear": ("2022-01-01","2022-10-15"),
           "Aug2024_vol_spike": ("2024-07-25","2024-08-15"), "2023_banks": ("2023-03-01","2023-04-01")}
    out = {}
    for k,(s,e) in win.items():
        seg = r.loc[s:e].dropna(); eqs = eq.loc[s:e]
        if len(seg) < 2: out[k]=None; continue
        out[k]=dict(total_ret=float(eqs.iloc[-1]/eqs.iloc[0]-1),
                    max_dd=float(((eqs-eqs.cummax())/eqs.cummax()).min()),
                    worst_day=float(seg.min()))
    return out


def main():
    data = load_v3()
    print("v3 PBO grid…")
    cols = {}
    for tse in (0.95, 0.97, 1.00):
        for bf in (0.25, 0.35, 0.50):
            for st in (0.20, 0.25):
                key = f"ts{tse}_bf{bf}_st{st}"
                try:
                    cols[key] = cfg_returns(data, tse, bf, st)
                except Exception as ex:
                    print("  fail", key, ex)
    R = pd.DataFrame(cols).dropna()
    pbo, medlogit = cscv_pbo(R)
    sh = R.apply(lambda x: x.mean()/x.std()*np.sqrt(252))
    print(f"  PBO={pbo:.1%}  median_logit={medlogit:+.3f}  configs={R.shape[1]}  Sharpe range [{sh.min():.2f},{sh.max():.2f}]")

    res = {"pbo": pbo, "median_logit": medlogit, "n_configs": int(R.shape[1]),
           "sharpe_min": float(sh.min()), "sharpe_max": float(sh.max())}
    for lab in ("IS", "OOS", "FULL"):
        res[f"mc_{lab}"] = mc(os.path.join(HERE, f"v3_trades_{lab}.csv"))
    sig = vtf3.CausalSignals(vtf3.SignalConfig()).build(data)
    res["regime"] = regimes(data, sig)
    res["stress"] = stress()
    json.dump(res, open(os.path.join(HERE, "v3_robustness.json"), "w"), indent=2)

    print("\nMonte Carlo (10k):")
    for lab in ("IS","OOS","FULL"):
        m = res[f"mc_{lab}"]
        if m: print(f"  {lab:4} median {m['median_return']*100:+.1f}%  5-95%[{m['p05']*100:+.1f},{m['p95']*100:+.1f}]  P(loss)={m['prob_loss']*100:.0f}%  medDD {m['median_maxdd']*100:.1f}%  worstDD {m['worst_maxdd']*100:.1f}%")
    print("\nRegime:")
    for k,v in res["regime"].items():
        if v["sharpe"] is not None: print(f"  {k:12} days={v['days']:4} annRet={v['ann_ret']*100:+6.1f}% Sharpe={v['sharpe']:+.2f}")
    print("\nStress:")
    for k,v in res["stress"].items():
        if v: print(f"  {k:18} ret={v['total_ret']*100:+6.1f}% maxDD={v['max_dd']*100:+6.1f}% worstDay={v['worst_day']*100:+.1f}%")


if __name__ == "__main__":
    main()
