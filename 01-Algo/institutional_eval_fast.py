"""
INSTITUTIONAL EVALUATION — Fast Vectorized Version
IS: 2020-2023  |  OOS: 2024-2025
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import skew as sk, kurtosis as kt, norm

sys.path.insert(0, r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion")
import importlib.util
spec = importlib.util.spec_from_file_location("mr", r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion\mean_reversion_v2_1.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

def fetch(t):
    df = yf.download(t, start="2019-06-01", end="2026-01-01", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df = df[["open","high","low","close","volume"]].dropna()
    df.index = pd.to_datetime(df.index)
    return df

def run_mr(df):
    sig = mr.MeanReversionFramework().run(df["close"])
    met, eq = mr.BacktestEngine(initial_cash=100_000, risk_pct=0.15, commission=0.001).run(sig)
    return eq, met, sig

def mets(eq, bm):
    r = eq.pct_change().dropna(); b = bm.reindex(r.index).fillna(0); n = len(r)
    peak = eq.cummax(); dd = (eq-peak)/peak
    sharpe = (r.mean()*252-0.04)/(r.std()*np.sqrt(252)) if r.std()>0 else 0
    downside = r[r<0].std()*np.sqrt(252)
    sortino = (r.mean()*252-0.04)/downside if downside>0 else 0
    yrs = n/252
    cagr = ((eq.iloc[-1]/eq.iloc[0])**(1/max(yrs,1e-6))-1)*100
    total_ret = (eq.iloc[-1]/eq.iloc[0]-1)*100
    ann_vol = r.std()*np.sqrt(252)*100
    max_dd = dd.min()*100
    avg_dd = dd[dd<0].mean()*100 if (dd<0).any() else 0
    pain = -dd[dd<0].mean()*100 if (dd<0).any() else 0
    ulcer = np.sqrt((dd**2).mean())*100
    calmar = cagr/abs(max_dd) if max_dd!=0 else 0
    dsr = sharpe*(1-(sk(r)/6)*sharpe+((kt(r)-3)/24)*sharpe**2) if n>30 and sharpe else sharpe
    psr = norm.cdf(sharpe/np.sqrt((1-sk(r)*sharpe+(kt(r)-1)/4*sharpe**2)/(n-1))) if n>30 and r.std()>0 else 0
    beta = np.cov(r,b)[0,1]/np.var(b) if np.var(b)>0 else 0
    alpha = (r.mean()*252-0.04-beta*(b.mean()*252-0.04))*100
    ir = (r-b).mean()/(r-b).std()*np.sqrt(252) if (r-b).std()>0 else 0
    return dict(cagr=cagr, total_ret=total_ret, ann_vol=ann_vol, max_dd=max_dd, avg_dd=avg_dd,
                pain=pain, ulcer=ulcer, sharpe=sharpe, sortino=sortino, calmar=calmar, dsr=dsr, psr=psr,
                skew=sk(r), kurt=kt(r), best=r.max()*100, worst=r.min()*100,
                beta=beta, alpha=alpha, ir=ir)

def mc_vec(rets, runs=1000):
    rets = rets.dropna().values; n = len(rets)
    if n < 30: return {}
    paths = np.cumprod(1+np.random.choice(rets, size=(runs,n)), axis=1)
    dd = 1 - paths / np.maximum.accumulate(paths, axis=1)
    cagr = paths[:,-1]**(252/n)-1
    return dict(mc_median_cagr=np.median(cagr)*100, mc_p5_cagr=np.percentile(cagr,5)*100,
                mc_p95_dd=np.percentile(dd.min(axis=1),95)*100,
                mc_prob20=(dd.min(axis=1)>0.2).mean()*100,
                mc_prob30=(dd.min(axis=1)>0.3).mean()*100)

def hurst(ts):
    ts = np.log(ts.dropna().values); ml = min(100, len(ts)//4)
    if ml < 10: return 0.5
    lags = range(2, ml)
    tau = [np.std(np.subtract(ts[l:], ts[:-l])) for l in lags]
    return np.polyfit(np.log(lags), np.log(tau), 1)[0]

BASKET = {
    "Metals": ["GC=F", "SI=F"],
    "Indices": ["SPY", "QQQ", "IWM"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD"],
    "Commodities": ["CL=F", "NG=F", "ZC=F"],
    "FX": ["EURUSD=X", "GBPUSD=X"],
}
IS_START, IS_END = "2020-01-01", "2023-12-31"
OOS_START, OOS_END = "2024-01-01", "2025-12-31"

bench = fetch("SPY")["close"].pct_change()
rows = []

for ac, tickers in BASKET.items():
    for t in tickers:
        print(f"\n{'='*40}\n{ac} | {t}\n{'='*40}")
        try:
            df = fetch(t)
            if len(df) < 300: continue
            df_is = df.loc[IS_START:IS_END]
            df_oos = df.loc[OOS_START:OOS_END]
            df_full = df.loc[IS_START:OOS_END]
            if len(df_is) < 100 or len(df_oos) < 50: continue

            eq_is, met_is, _ = run_mr(df_is)
            eq_oos, met_oos, _ = run_mr(df_oos)
            eq_full, met_full, sig_full = run_mr(df_full)

            m_is = mets(eq_is, bench); m_oos = mets(eq_oos, bench); m_full = mets(eq_full, bench)
            mc = mc_vec(eq_full.pct_change())
            pbo = max(0, (m_is["sharpe"]-m_oos["sharpe"])/abs(m_is["sharpe"])) if m_is["sharpe"] and m_is["sharpe"] != 0 else 0.5
            h = hurst(df_full["close"])

            rows.append({
                "class": ac, "ticker": t,
                "is_cagr": m_is["cagr"], "is_sharpe": m_is["sharpe"], "is_dd": m_is["max_dd"],
                "oos_cagr": m_oos["cagr"], "oos_sharpe": m_oos["sharpe"], "oos_dd": m_oos["max_dd"],
                "total_ret": m_full["total_ret"], "cagr": m_full["cagr"],
                "ann_vol": m_full["ann_vol"], "max_dd": m_full["max_dd"],
                "avg_dd": m_full["avg_dd"], "pain": m_full["pain"], "ulcer": m_full["ulcer"],
                "sharpe": m_full["sharpe"], "sortino": m_full["sortino"], "calmar": m_full["calmar"],
                "dsr": m_full["dsr"], "psr": m_full["psr"],
                "trades": met_full.get("total_trades",0), "win_rate": met_full.get("win_rate_pct",0),
                "pf": met_full.get("profit_factor",0), "expectancy": met_full.get("avg_pnl_pct",0),
                "skew": m_full["skew"], "kurt": m_full["kurt"], "best": m_full["best"], "worst": m_full["worst"],
                "beta": m_full["beta"], "alpha": m_full["alpha"], "ir": m_full["ir"],
                "hurst": h, "pbo": pbo, **mc,
            })
            print(f"  IS  CAGR={m_is['cagr']:.1f}% Sharpe={m_is['sharpe']:.2f} DD={m_is['max_dd']:.1f}%")
            print(f"  OOS CAGR={m_oos['cagr']:.1f}% Sharpe={m_oos['sharpe']:.2f} DD={m_oos['max_dd']:.1f}%")
            print(f"  PBO={pbo:.1%} Hurst={h:.3f}")
        except Exception as e:
            print(f"  ERROR: {e}")

df = pd.DataFrame(rows)
csv = r"C:\Users\Jash\Documents\Algo\01-Algo\institutional_results.csv"
df.to_csv(csv, index=False)
print("\n" + "="*80)
print("  CONSOLIDATED INSTITUTIONAL METRICS")
print("="*80)
for ac in df["class"].unique():
    print(f"\n--- {ac} ---")
    sub = df[df["class"]==ac][["ticker","cagr","sharpe","max_dd","sortino","calmar","win_rate","pf","pbo","trades"]]
    print(sub.to_string(index=False))
print(f"\nSaved to {csv}")
