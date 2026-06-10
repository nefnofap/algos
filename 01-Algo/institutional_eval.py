"""
INSTITUTIONAL QUANTITATIVE EVALUATION FRAMEWORK
Hedge Fund Standard — $10M+ deployment readiness assessment
IS: 2020-2023  |  OOS: 2024-2025
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from scipy.stats import skew as scipy_skew, kurtosis as scipy_kurt, norm

sys.path.insert(0, r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion")

# ── DATA FETCH ───────────────────────────────────────────────────────────
def fetch(ticker: str):
    df = yf.download(ticker, start="2019-06-01", end="2026-01-01",
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower().strip() for c in df.columns]
    df = df[["open","high","low","close","volume"]].dropna()
    df.index = pd.to_datetime(df.index)
    return df

# ── MEAN REVERSION v2.1 (via importlib) ──────────────────────────────────
import importlib.util
spec = importlib.util.spec_from_file_location(
    "mr", r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion\mean_reversion_v2_1.py"
)
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

def run_mr(df: pd.DataFrame):
    fw = mr.MeanReversionFramework()
    signals = fw.run(df["close"])
    eng = mr.BacktestEngine(initial_cash=100_000, risk_pct=0.15, commission=0.001)
    metrics, equity = eng.run(signals)
    return equity, metrics, signals

# ── METRICS ENGINE ───────────────────────────────────────────────────────
class Metrics:
    def __init__(self, equity: pd.Series, bm_rets: pd.Series):
        self.eq = equity.dropna()
        self.rets = self.eq.pct_change().dropna()
        self.bm = bm_rets.reindex(self.rets.index).fillna(0)
        self.n = len(self.rets)
    
    # Performance
    def total_return(self): return (self.eq.iloc[-1]/self.eq.iloc[0]-1)*100
    def cagr(self):
        years = len(self.eq)/252
        return ((self.eq.iloc[-1]/self.eq.iloc[0])**(1/max(years,1e-6))-1)*100
    def ann_return(self): return self.rets.mean()*252*100
    def ann_vol(self): return self.rets.std()*np.sqrt(252)*100
    def max_dd(self):
        peak = self.eq.cummax()
        return ((self.eq-peak)/peak).min()*100
    def avg_dd(self):
        peak = self.eq.cummax(); dd = (self.eq-peak)/peak
        return dd[dd<0].mean()*100 if (dd<0).any() else 0
    def pain_index(self):
        peak = self.eq.cummax(); dd = (self.eq-peak)/peak
        return -dd[dd<0].mean()*100 if (dd<0).any() else 0
    def ulcer_index(self):
        peak = self.eq.cummax(); dd_sq = ((self.eq-peak)/peak)**2
        return np.sqrt(dd_sq.mean())*100
    
    # Risk-adjusted
    def sharpe(self):
        ex = self.rets.mean()*252 - 0.04
        return ex/(self.rets.std()*np.sqrt(252)) if self.rets.std()>0 else 0
    def sortino(self):
        downside = self.rets[self.rets<0].std()*np.sqrt(252)
        ex = self.rets.mean()*252 - 0.04
        return ex/downside if downside>0 else 0
    def calmar(self): return self.cagr()/abs(self.max_dd()) if self.max_dd()!=0 else 0
    def dsr(self):
        s = self.sharpe()
        sk = scipy_skew(self.rets) if self.n>2 else 0
        ku = scipy_kurt(self.rets) if self.n>2 else 3
        return s*(1-(sk/6)*s+((ku-3)/24)*s**2) if s and self.n>30 else s
    def psr(self):
        s = self.sharpe()
        if self.n < 30: return 0
        sk = scipy_skew(self.rets); ku = scipy_kurt(self.rets)
        sigma = np.sqrt((1-sk*s+(ku-1)/4*s**2)/(self.n-1))
        return norm.cdf(s/sigma) if sigma>0 else 0.5
    
    # Benchmark
    def beta(self):
        cov = np.cov(self.rets, self.bm)[0,1]
        var = np.var(self.bm)
        return cov/var if var>0 else 0
    def alpha(self):
        return (self.rets.mean()*252 - 0.04 - self.beta()*(self.bm.mean()*252-0.04))*100
    def info_ratio(self):
        diff = self.rets - self.bm
        return diff.mean()/diff.std()*np.sqrt(252) if diff.std()>0 else 0
    
    # Distribution
    def skewness(self): return scipy_skew(self.rets)
    def kurt(self): return scipy_kurt(self.rets)
    def best_day(self): return self.rets.max()*100
    def worst_day(self): return self.rets.min()*100

# ── TRADE STATISTICS ─────────────────────────────────────────────────────
def trade_stats(trades):
    closed = [t for t in trades if not t.get("partial", False)]
    if not closed: return {}
    wins = [t for t in closed if t.get("win")]
    losses = [t for t in closed if not t.get("win")]
    wp = [t["pnl_pct"]*100 for t in wins]; lp = [t["pnl_pct"]*100 for t in losses]
    max_cw=max_cl=cw=cl=0
    for t in closed:
        cw, cl = (cw+1, 0) if t.get("win") else (0, cl+1)
        max_cw, max_cl = max(max_cw, cw), max(max_cl, cl)
    return {
        "trades": len(closed), "win_rate": len(wins)/len(closed)*100,
        "pf": abs(sum(wp))/abs(sum(lp)) if lp else float('inf'),
        "expectancy": np.mean([t["pnl_pct"]*100 for t in closed]),
        "avg_win": np.mean(wp) if wp else 0, "avg_loss": np.mean(lp) if lp else 0,
        "rr_ratio": abs(np.mean(wp))/abs(np.mean(lp)) if lp and wp else 0,
        "max_cw": max_cw, "max_cl": max_cl,
    }

# ── MONTE CARLO ──────────────────────────────────────────────────────────
def monte_carlo(returns: pd.Series, n_runs=10000):
    rets = returns.dropna().values; n = len(rets); runs = []
    for _ in range(n_runs):
        path = [1.0]
        for _ in range(n): path.append(path[-1]*(1+np.random.choice(rets)))
        eq = pd.Series(path)
        peak = eq.cummax(); dd = (eq-peak)/peak
        runs.append({"final": eq.iloc[-1], "cagr": (eq.iloc[-1])**(252/n)-1,
                     "max_dd": dd.min(), "prob_20": dd.min()<-0.2, "prob_30": dd.min()<-0.3})
    df = pd.DataFrame(runs)
    return {"median_cagr": df["cagr"].median()*100, "p5_cagr": df["cagr"].quantile(0.05)*100,
            "p95_dd": df["max_dd"].quantile(0.05)*100, "prob_20": df["prob_20"].mean()*100,
            "prob_30": df["prob_30"].mean()*100}

# ── HURST / REGIME ───────────────────────────────────────────────────────
def hurst(ts):
    ts = np.log(ts.dropna().values); max_lag = min(100, len(ts)//4)
    if max_lag < 10: return 0.5
    lags = range(2, max_lag)
    tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
    reg = np.polyfit(np.log(lags), np.log(tau), 1)
    return reg[0]

# ── MAIN ─────────────────────────────────────────────────────────────────
BASKET = {
    "Metals": ["GC=F", "SI=F"],
    "Indices": ["SPY", "QQQ", "IWM"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD"],
    "Commodities": ["CL=F", "NG=F", "ZC=F"],
    "FX": ["EURUSD=X", "GBPUSD=X"],
}
IS_START, IS_END = "2020-01-01", "2023-12-31"
OOS_START, OOS_END = "2024-01-01", "2025-12-31"

benchmark = fetch("SPY")["close"].pct_change()
rows = []

for ac, tickers in BASKET.items():
    for t in tickers:
        print(f"\n{'='*50}\n{ac} | {t}\n{'='*50}")
        try:
            df = fetch(t)
            if len(df) < 300: continue
            df_is = df.loc[IS_START:IS_END]
            df_oos = df.loc[OOS_START:OOS_END]
            df_full = df.loc[IS_START:OOS_END]
            if len(df_is) < 100 or len(df_oos) < 50: continue
            
            eq_is, met_is, _ = run_mr(df_is)
            eq_oos, met_oos, _ = run_mr(df_oos)
            eq_full, met_full, _ = run_mr(df_full)
            
            m_is = Metrics(eq_is, benchmark)
            m_oos = Metrics(eq_oos, benchmark)
            m_full = Metrics(eq_full, benchmark)
            
            ts = {
                "trades": met_full.get("total_trades",0),
                "win_rate": met_full.get("win_rate_pct",0),
                "pf": met_full.get("profit_factor",0),
                "expectancy": met_full.get("avg_pnl_pct",0),
            }
            mc = monte_carlo(eq_full.pct_change())
            h = hurst(df_full["close"])
            
            # Simple PBO = IS/OOS Sharpe degradation
            is_s = m_is.sharpe(); oos_s = m_oos.sharpe()
            pbo = max(0, (is_s-oos_s)/abs(is_s)) if is_s and is_s != 0 else 0.5
            
            rows.append({
                "class": ac, "ticker": t, "bars": len(df_full),
                # IS
                "is_cagr": m_is.cagr(), "is_sharpe": m_is.sharpe(), "is_dd": m_is.max_dd(),
                # OOS
                "oos_cagr": m_oos.cagr(), "oos_sharpe": m_oos.sharpe(), "oos_dd": m_oos.max_dd(),
                # Full
                "total_ret": m_full.total_return(), "cagr": m_full.cagr(),
                "ann_vol": m_full.ann_vol(), "max_dd": m_full.max_dd(),
                "avg_dd": m_full.avg_dd(), "pain": m_full.pain_index(),
                "ulcer": m_full.ulcer_index(), "sharpe": m_full.sharpe(),
                "sortino": m_full.sortino(), "calmar": m_full.calmar(),
                "dsr": m_full.dsr(), "psr": m_full.psr(),
                # Trade
                "trades": ts.get("trades",0), "win_rate": ts.get("win_rate",0),
                "pf": ts.get("pf",0), "expectancy": ts.get("expectancy",0),
                "avg_win": ts.get("avg_win",0), "avg_loss": ts.get("avg_loss",0),
                "rr": ts.get("rr_ratio",0), "max_cw": ts.get("max_cw",0), "max_cl": ts.get("max_cl",0),
                # Distribution
                "skew": m_full.skewness(), "kurt": m_full.kurt(),
                "best": m_full.best_day(), "worst": m_full.worst_day(),
                # Benchmark
                "beta": m_full.beta(), "alpha": m_full.alpha(), "ir": m_full.info_ratio(),
                # Robustness
                "hurst": h, "pbo": pbo,
                "mc_median_cagr": mc["median_cagr"], "mc_p5_cagr": mc["p5_cagr"],
                "mc_p95_dd": mc["p95_dd"], "mc_prob20": mc["prob_20"], "mc_prob30": mc["prob_30"],
            })
            print(f"  IS  CAGR={m_is.cagr():.1f}% Sharpe={m_is.sharpe():.2f} DD={m_is.max_dd():.1f}%")
            print(f"  OOS CAGR={m_oos.cagr():.1f}% Sharpe={m_oos.sharpe():.2f} DD={m_oos.max_dd():.1f}%")
            print(f"  PBO={pbo:.1%} Hurst={h:.3f}")
        except Exception as e:
            print(f"  ERROR: {e}")

# ── SAVE & PRINT ──────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
csv = r"C:\Users\Jash\Documents\Algo\01-Algo\institutional_results.csv"
df.to_csv(csv, index=False)
print("\n" + "="*100)
print(df.to_string(index=False))
print(f"\nSaved to {csv}")
