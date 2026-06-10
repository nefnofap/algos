"""Main IS/OOS backtest + metrics driver. Reuses the framework's own classes."""
from __future__ import annotations
import os, sys, json, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_data import load_real
import metrics as M

# import the framework module despite the space in folder name
spec = importlib.util.spec_from_file_location(
    "vtf", os.path.join(ROOT, "volatility_trading_framework.py"))
vtf = importlib.util.module_from_spec(spec); spec.loader.exec_module(vtf)

IS_START, IS_END = "2020-01-01", "2023-12-31"
OOS_START, OOS_END = "2024-01-01", "2025-12-31"
INIT = 100_000.0


def build_signals(params: dict | None = None) -> pd.DataFrame:
    data = load_real()
    p = dict(garch_threshold_pct=5.0, vote_threshold=2, garch_lookback=252,
             vix_lookback=63, bb_period=20, bb_num_std=2.0,
             bb_high_bw=0.40, bb_low_bw=0.15)
    if params:
        p.update(params)
    fw = vtf.TripleModelVolatilityFramework(**p)
    df = fw.run(data["spx"], data["vix"])
    return df


def backtest_slice(df: pd.DataFrame, start, end, max_hold=10):
    sl = df.loc[start:end].copy()
    eng = vtf.VIXFuturesBacktest(initial_cash=INIT, commission_per_rt=4.0,
                                 slippage_per_contract=50.0, max_hold_days=max_hold)
    eq, trades = eng.run(sl)
    return sl, eq, trades


def evaluate(df, label, start, end, n_trials=1):
    sl, eq, trades = backtest_slice(df, start, end)
    data = load_real()
    bench = data["spx"].loc[start:end]
    m = M.all_metrics(eq["equity"], trades, bench, n_trials=n_trials)
    m["label"] = label
    m["period"] = f"{start} -> {end}"
    return m, eq, trades, sl


def fmt(m):
    def g(k, d="n/a"):
        v = m.get(k, d)
        return v
    L = []
    L.append(f"  Period               : {m['period']}")
    L.append(f"  Trading days         : {m['n_days']}  ({m['years']:.2f} yrs)")
    L.append(f"  Total return         : {m['total_return']*100:+.2f}%")
    L.append(f"  CAGR                 : {m['cagr']*100:+.2f}%")
    L.append(f"  Annual volatility    : {m['ann_vol']*100:.2f}%")
    L.append(f"  Max drawdown         : {m['max_drawdown']*100:.2f}%")
    L.append(f"  Avg drawdown         : {m['avg_drawdown']*100:.2f}%")
    L.append(f"  Pain index           : {m['pain_index']*100:.2f}%")
    L.append(f"  Ulcer index          : {m['ulcer_index']*100:.2f}%")
    L.append(f"  Sharpe               : {m['sharpe']:.3f}")
    L.append(f"  Sortino              : {m['sortino']:.3f}")
    L.append(f"  Calmar               : {m['calmar']:.3f}")
    L.append(f"  Prob. Sharpe (PSR)   : {m['psr']:.3f}")
    L.append(f"  Deflated Sharpe      : {m['deflated_sharpe']:.3f}")
    L.append(f"  --- trades ---")
    L.append(f"  N trades             : {m.get('trade_n_trades',0)}")
    if m.get('trade_n_trades', 0):
        L.append(f"  Win rate             : {m['trade_win_rate']*100:.1f}%")
        L.append(f"  Profit factor        : {m['trade_profit_factor']:.2f}")
        L.append(f"  Expectancy/trade     : ${m['trade_expectancy']:,.0f}")
        L.append(f"  Avg winner           : ${m['trade_avg_winner']:,.0f}")
        L.append(f"  Avg loser            : ${m['trade_avg_loser']:,.0f}")
        L.append(f"  Reward/risk          : {m['trade_reward_risk']:.2f}")
        L.append(f"  Max consec W / L     : {m['trade_max_consec_wins']} / {m['trade_max_consec_losses']}")
        L.append(f"  Total net P&L        : ${m['trade_total_net']:,.0f}")
    L.append(f"  --- distribution ---")
    L.append(f"  Skew / Kurtosis      : {m['dist_skew']:.2f} / {m['dist_kurtosis']:.2f}")
    L.append(f"  Best / Worst day      : {m['dist_best_day']*100:+.2f}% / {m['dist_worst_day']*100:+.2f}%")
    L.append(f"  --- benchmark (SPX) ---")
    L.append(f"  Alpha (ann)          : {m['bench_alpha']*100:+.2f}%")
    L.append(f"  Beta                 : {m['bench_beta']:+.3f}")
    L.append(f"  Information ratio    : {m['bench_information_ratio']:.3f}")
    return "\n".join(L)


def main():
    print("Building signals on REAL data (rolling GARCH refit — patience)…")
    df = build_signals()
    sc = df["combined_signal"].value_counts()
    print(f"Signals  LONG={sc.get(1,0)}  SHORT={sc.get(-1,0)}  FLAT={sc.get(0,0)}")

    results = {}
    for label, s, e in [("IS", IS_START, IS_END), ("OOS", OOS_START, OOS_END),
                        ("FULL", IS_START, OOS_END)]:
        # n_trials=12 reflects the ~grid of params the strategy exposes (see PBO)
        nt = 12 if label == "IS" else 1
        m, eq, trades, sl = evaluate(df, label, s, e, n_trials=nt)
        results[label] = m
        print("\n" + "=" * 60)
        print(f"  {label} BACKTEST")
        print("=" * 60)
        print(fmt(m))
        eq.to_csv(os.path.join(HERE, f"equity_{label}.csv"))
        pd.DataFrame(trades).to_csv(os.path.join(HERE, f"trades_{label}.csv"), index=False)

    # save signal frame for downstream scripts
    df.to_csv(os.path.join(HERE, "signals_full.csv"))
    with open(os.path.join(HERE, "metrics.json"), "w") as f:
        json.dump({k: {kk: (None if isinstance(vv, float) and (np.isnan(vv) or np.isinf(vv)) else vv)
                       for kk, vv in v.items() if not isinstance(vv, str)}
                   | {"label": v["label"], "period": v["period"]}
                   for k, v in results.items()}, f, indent=2, default=str)
    print("\nSaved equity/trades/metrics to _eval/")


if __name__ == "__main__":
    main()
