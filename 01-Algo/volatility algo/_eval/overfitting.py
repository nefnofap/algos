"""PBO (Probability of Backtest Overfitting, Bailey/Lopez de Prado CSCV) and
a combinatorially-purged CV sketch over the strategy's parameter grid.

We build a matrix of per-period returns for a grid of N parameter
configurations, then run CSCV: split T time-blocks into S groups, for every
combination of S/2 in-sample blocks pick the config with best IS Sharpe, and
measure its OOS rank. PBO = fraction of combinations where the IS-best config
underperforms the OOS median (logit < 0)."""
from __future__ import annotations
import os, sys, itertools
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import importlib.util
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("vtf", os.path.join(ROOT, "volatility_trading_framework.py"))
vtf = importlib.util.module_from_spec(spec); spec.loader.exec_module(vtf)
from eval_data import load_real

IS_START, OOS_END = "2020-01-01", "2025-12-31"
INIT = 100_000.0

# Parameter grid (the knobs the strategy actually exposes)
GRID = []
for thr in (3.0, 5.0, 8.0):
    for vlb in (42, 63, 126):
        for hold in (5, 10):
            GRID.append(dict(garch_threshold_pct=thr, vix_lookback=vlb, max_hold=hold))


def config_daily_returns(data, cfg):
    fw = vtf.TripleModelVolatilityFramework(
        garch_threshold_pct=cfg["garch_threshold_pct"], vote_threshold=2,
        garch_lookback=252, vix_lookback=cfg["vix_lookback"],
        bb_period=20, bb_num_std=2.0, bb_high_bw=0.40, bb_low_bw=0.15)
    df = fw.run(data["spx"], data["vix"]).loc[IS_START:OOS_END]
    eng = vtf.VIXFuturesBacktest(initial_cash=INIT, commission_per_rt=4.0,
                                 slippage_per_contract=50.0, max_hold_days=cfg["max_hold"])
    eq, _ = eng.run(df)
    return eq["equity"].pct_change().dropna()


def cscv_pbo(R: pd.DataFrame, S: int = 10):
    """R: T x N matrix of daily returns per config. Returns PBO."""
    T = len(R)
    blocks = np.array_split(np.arange(T), S)
    combos = list(itertools.combinations(range(S), S // 2))
    logits = []
    def sharpe(x):
        sd = x.std()
        return x.mean() / sd * np.sqrt(252) if sd > 0 else 0.0
    for is_groups in combos:
        is_idx = np.concatenate([blocks[g] for g in is_groups])
        oos_idx = np.concatenate([blocks[g] for g in range(S) if g not in is_groups])
        is_sr = R.iloc[is_idx].apply(sharpe)
        oos_sr = R.iloc[oos_idx].apply(sharpe)
        n_star = is_sr.idxmax()                       # best IS config
        # OOS rank of the IS-best config (fractional)
        rank = (oos_sr.rank(pct=True))[n_star]
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))
    logits = np.array(logits)
    pbo = float((logits <= 0).mean())
    return pbo, logits


def main():
    data = load_real()
    print(f"Computing {len(GRID)} parameter configs for CSCV/PBO…")
    cols = {}
    for i, cfg in enumerate(GRID):
        key = f"thr{cfg['garch_threshold_pct']}_vlb{cfg['vix_lookback']}_h{cfg['max_hold']}"
        try:
            cols[key] = config_daily_returns(data, cfg)
            sr = cols[key].mean()/cols[key].std()*np.sqrt(252) if cols[key].std()>0 else 0
            print(f"  [{i+1}/{len(GRID)}] {key:28} Sharpe={sr:.3f}")
        except Exception as e:
            print(f"  [{i+1}/{len(GRID)}] {key} FAILED {e}")
    R = pd.DataFrame(cols).dropna()
    pbo, logits = cscv_pbo(R, S=10)
    print("\n" + "=" * 50)
    print(f"  PBO (Prob. of Backtest Overfitting): {pbo:.1%}")
    print(f"  Configs tested                     : {R.shape[1]}")
    print(f"  CSCV combinations                  : {len(logits)}")
    print(f"  Median logit                       : {np.median(logits):+.3f}")
    print("=" * 50)
    R.to_csv(os.path.join(HERE, "cscv_returns.csv"))
    import json
    json.dump({"pbo": pbo, "n_configs": int(R.shape[1]),
               "median_logit": float(np.median(logits))},
              open(os.path.join(HERE, "pbo.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
