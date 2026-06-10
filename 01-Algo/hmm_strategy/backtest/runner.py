"""Backtest runner — orchestrates walk-forward + metrics + reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from hmm_strategy.config import Config
from hmm_strategy.strategy.core import HMMStrategy
from hmm_strategy.backtest.walkforward import walk_forward
from hmm_strategy.backtest.metrics import perf, trade_stats, bucket_edge, tstat


def run_backtest(config: Config) -> dict:
    """Run the full walk-forward backtest and return a results dictionary.

    Returns
    -------
    dict with keys:
        metrics      : dict — total_return, sharpe, max_dd, n_trades, win_rate, pf
        signal_edge  : dict — mean, tstat, n of aligned next-bar returns
        regime_tbl   : pd.DataFrame — per-state summary
        equity       : pd.Series — equity curve (log returns)
        trades       : dict — trade_stats output
        buckets      : list — confidence-bucket edge breakdown
        config       : Config — input config (for reproducibility)
    """
    strategy = HMMStrategy(config)
    raw, features = strategy.load_data()

    r = features["returns"].values.astype(float)
    ret_next = np.empty_like(r)
    ret_next[:-1] = r[1:]
    ret_next[-1] = np.nan

    print(f"[backtest] {config.ticker} | {len(features)} {config.interval} bars | "
          f"n_states={config.n_states} | gate={config.confidence_gate} | "
          f"risk={config.risk_pct_per_session:.2%} | ATRx{config.atr_multiplier}")

    # --- walk-forward OOS ---
    wf = walk_forward(features, raw, config)
    pos = wf["positions"]
    sized = wf["sized_positions"]
    top_prob = wf["top_prob"]
    aligned = wf["aligned"]
    aligned_ung = wf["aligned_ungated"]

    # --- strategy log returns (sized positions * next-bar return) ---
    strat_ret = np.where(
        np.isfinite(sized) & (sized != 0),
        sized * ret_next,
        0.0,
    )
    valid = np.isfinite(sized)
    strat_ret = strat_ret[valid]

    # --- metrics ---
    p = perf(strat_ret)
    ts = trade_stats(pos[valid].astype(int), ret_next[valid])
    m = np.isfinite(aligned)
    al = aligned[m]

    # --- confidence-bucket monotonicity ---
    buckets = []
    for lbl, lo, hi in [
        ("ungated   ", 0.0, 1.01),
        ("7/8 0.875+", config.confidence_gate, 1.01),
        ("8/8 0.97+ ", 0.97, 1.01),
    ]:
        if lbl.startswith("ungated"):
            x = aligned_ung[np.isfinite(aligned_ung)]
            buckets.append({"label": lbl, "n": len(x), "mean": x.mean(), "t": tstat(x)})
        else:
            n_, mu_, t_ = bucket_edge(
                top_prob,
                np.where(np.isfinite(pos) & (pos != 0), pos * ret_next, np.nan),
                lo, hi,
            )
            buckets.append({"label": lbl, "n": n_, "mean": mu_, "t": t_})

    # --- regime summary ---
    directions = wf["directions"]
    exp_returns = wf["exp_returns"]
    regime_tbl = pd.DataFrame({
        "direction": directions,
        "expected_return": exp_returns,
    })
    regime_tbl = regime_tbl.sort_values("expected_return")

    # --- equity curve ---
    equity = pd.Series(
        np.exp(np.cumsum(strat_ret)),
        index=features.index[valid],
        name="equity",
    )

    results = {
        "metrics": p,
        "signal_edge": {"mean": float(al.mean()), "tstat": tstat(al), "n": int(len(al))},
        "regime_tbl": regime_tbl,
        "equity": equity,
        "trades": ts,
        "buckets": buckets,
        "config": config,
        "wf": wf,
    }

    print(f"\n{'='*60}")
    print(f"  WALK-FORWARD BACKTEST  ({config.ticker} {config.interval})")
    print(f"{'='*60}")
    print(f"Signal edge    : mean={al.mean():+.6f}  t={tstat(al):+.2f}  n={len(al)}")
    print(f"Trade struct   : trades={ts['n']}  win={ts['win']:.3f}  "
          f"PF={ts['pf']:.2f}  avg_trade={ts.get('avg_ret', float('nan')):+.4f}")
    print(f"Equity         : return={p['total_return']:+.2%}  "
          f"sharpe={p['sharpe']:+.2f}  maxDD={p['max_dd']:+.2%}")
    print(f"\n{'='*60}")
    print("  REGIME SUMMARY (sorted by expected return)")
    print(f"{'='*60}")
    with pd.option_context("display.float_format", lambda v: f"{v:+.6f}"):
        print(regime_tbl)
    print(f"\n{'='*60}")
    print("  CONFIDENCE BUCKETS")
    print(f"{'='*60}")
    for b in buckets:
        print(f"  {b['label']}: n={b['n']:5d}  mean={b['mean']:+.6f}  t={b['t']:+.2f}")
    print(f"{'='*60}\n")

    return results


def save_plot(results: dict, path: Optional[str] = None) -> Optional[str]:
    """Save the equity curve as a PNG."""
    equity = results.get("equity")
    config = results.get("config")
    if equity is None or config is None:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    if path is None:
        path = config.plot_filename
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(equity.index, equity.values, linewidth=0.8)
    ax.set_title(f"HMM Strategy Equity — {config.ticker} ({config.interval})")
    ax.set_xlabel("Time")
    ax.set_ylabel("Equity (normalized)")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] saved to {path}")
    return path
