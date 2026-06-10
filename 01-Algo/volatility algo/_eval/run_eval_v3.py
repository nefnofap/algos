"""v3 IS/OOS evaluation + robustness, reusing metrics.py."""
from __future__ import annotations
import os, sys, json, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import metrics as M
from eval_data_v3 import load_v3

spec = importlib.util.spec_from_file_location(
    "vtf3", os.path.join(ROOT, "volatility_trading_framework_v3.py"))
vtf3 = importlib.util.module_from_spec(spec)
sys.modules["vtf3"] = vtf3   # dataclass introspection needs module registered
spec.loader.exec_module(vtf3)

IS_START, IS_END = "2020-01-01", "2023-12-31"
OOS_START, OOS_END = "2024-01-01", "2025-12-31"
INIT = 100_000.0


def evaluate(data, signals, label, start, end, n_trials=1):
    sub = data.loc[start:end]
    sig = signals.loc[start:end]
    rc = vtf3.RiskConfig()
    res = vtf3.VolETPBacktest(rc, INIT).run(sub, sig)
    for t in res.trades:
        t["net_pnl"] = t["ret"] * INIT; t["gross_pnl"] = t["net_pnl"]
    eq = res.equity["equity"]
    bench = data["spx"].loc[start:end]
    m = M.all_metrics(eq, res.trades, bench, n_trials=n_trials)
    m["label"] = label; m["period"] = f"{start} -> {end}"
    return m, res


def fmt(m):
    L = [f"  Period               : {m['period']}",
         f"  Trading days         : {m['n_days']} ({m['years']:.2f} yrs)",
         f"  Total return         : {m['total_return']*100:+.2f}%",
         f"  CAGR                 : {m['cagr']*100:+.2f}%",
         f"  Annual volatility    : {m['ann_vol']*100:.2f}%",
         f"  Max drawdown         : {m['max_drawdown']*100:.2f}%",
         f"  Pain / Ulcer         : {m['pain_index']*100:.2f}% / {m['ulcer_index']*100:.2f}%",
         f"  Sharpe               : {m['sharpe']:.3f}",
         f"  Sortino              : {m['sortino']:.3f}",
         f"  Calmar               : {m['calmar']:.3f}",
         f"  PSR / Deflated SR    : {m['psr']:.3f} / {m['deflated_sharpe']:.3f}",
         f"  --- trades ---",
         f"  N trades             : {m.get('trade_n_trades',0)}"]
    if m.get('trade_n_trades', 0):
        L += [f"  Win rate             : {m['trade_win_rate']*100:.1f}%",
              f"  Profit factor        : {m['trade_profit_factor']:.2f}",
              f"  Expectancy/trade     : ${m['trade_expectancy']:,.0f}",
              f"  Reward/risk          : {m['trade_reward_risk']:.2f}",
              f"  Max consec W / L     : {m['trade_max_consec_wins']} / {m['trade_max_consec_losses']}"]
    L += [f"  --- distribution ---",
          f"  Skew / Kurtosis      : {m['dist_skew']:.2f} / {m['dist_kurtosis']:.2f}",
          f"  Best / Worst day      : {m['dist_best_day']*100:+.2f}% / {m['dist_worst_day']*100:+.2f}%",
          f"  --- benchmark (SPX) ---",
          f"  Alpha / Beta / IR    : {m['bench_alpha']*100:+.2f}% / {m['bench_beta']:+.3f} / {m['bench_information_ratio']:.3f}"]
    return "\n".join(L)


def main():
    data = load_v3()
    print("Building v3 signals on REAL data (rolling GARCH refit)…")
    signals = vtf3.CausalSignals(vtf3.SignalConfig()).build(data)
    sc = signals["signal"].value_counts()
    print(f"Signals  LONG_VXX={sc.get(1,0)}  SHORT_VXX={sc.get(-1,0)}  FLAT={sc.get(0,0)}")

    results = {}
    for label, s, e in [("IS", IS_START, IS_END), ("OOS", OOS_START, OOS_END),
                        ("FULL", IS_START, OOS_END)]:
        nt = 16 if label == "IS" else 1
        m, res = evaluate(data, signals, label, s, e, n_trials=nt)
        results[label] = m
        print("\n" + "=" * 60); print(f"  v3 {label} BACKTEST"); print("=" * 60)
        print(fmt(m))
        res.equity.to_csv(os.path.join(HERE, f"v3_equity_{label}.csv"))
        pd.DataFrame(res.trades).to_csv(os.path.join(HERE, f"v3_trades_{label}.csv"), index=False)

    signals.join(data).to_csv(os.path.join(HERE, "v3_signals_full.csv"))
    json.dump({k: {kk: (None if isinstance(vv, float) and (np.isnan(vv) or np.isinf(vv)) else vv)
                   for kk, vv in v.items() if not isinstance(vv, str)}
               | {"label": v["label"], "period": v["period"]}
               for k, v in results.items()},
              open(os.path.join(HERE, "v3_metrics.json"), "w"), indent=2, default=str)
    print("\nSaved v3 artifacts to _eval/")


if __name__ == "__main__":
    main()
