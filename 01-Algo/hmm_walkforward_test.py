"""
hmm_walkforward_test.py
=======================

Honest walk-forward test of the HMM regime algo (hmm_regime_algo.py) on BTC
hourly bars. "Honest" means two things, both lessons from the HODLOD post-mortem:

  1. REFIT per expanding window. The model at each test bar was fit ONLY on bars
     before it (warm-started from the previous fold for speed/stability). The
     shipped btc_regime_model.json is NOT used for trading — it would be in-sample
     to this very window.
  2. FILTERED posteriors only for decisions: P(state_t | x_1..t). A side panel
     reports what SMOOTHED (future-using) decisions would have looked like, to
     quantify the lookahead we are NOT taking.

Decision rule (your spec): take the dominant regime's direction only when its
filtered posterior >= the confidence gate (7/8 = 0.875). Direction per regime is
the sign of its expected per-bar return (from emission means).

Outputs
-------
  * EM sanity: my numpy EM log-likelihood vs the shipped model's.
  * Q2 (signal edge): mean sign-aligned next-bar return + t-stat, OOS.
  * Confidence-bucket monotonicity: ungated vs 7/8 vs 8/8.
  * Q1 (trade structure): win rate, profit factor, return, max DD, # trades.
  * Leak panel: filtered vs smoothed aligned edge on a fixed full-data fit.

Data: yfinance BTC-USD 730d 1h (the model's native window). Falls back to the
local BTCUSD_5m.csv resampled to 1h if the network is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hmm_regime_algo import (   # noqa: E402
    DiagGaussianHMM, Scaler, build_features,
    state_directions, positions_from_posteriors,
)

HOURS_PER_YEAR = 24 * 365


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_btc_hourly() -> pd.DataFrame:
    """BTC-USD hourly, 730d. yfinance first; local 5m resampled as fallback."""
    try:
        import yfinance as yf
        df = yf.download("BTC-USD", period="730d", interval="1h",
                         auto_adjust=True, progress=False)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            print(f"[data] yfinance BTC-USD: {len(df)} hourly bars "
                  f"{df.index[0]} -> {df.index[-1]}")
            return df
        raise RuntimeError("empty yfinance response")
    except Exception as exc:
        print(f"[data] yfinance unavailable ({exc}); resampling local BTCUSD_5m.csv")
        csv = HERE / "summarized results" / "data" / "BTCUSD_5m.csv"
        raw = pd.read_csv(csv)
        tcol = [c for c in raw.columns if c.lower() in ("time", "timestamp", "date", "datetime")][0]
        raw[tcol] = pd.to_datetime(raw[tcol])
        raw = raw.set_index(tcol)
        raw.columns = [c.capitalize() for c in raw.columns]
        df = raw.resample("1h").agg({"Open": "first", "High": "max", "Low": "min",
                                     "Close": "last", "Volume": "sum"}).dropna()
        print(f"[data] local resampled: {len(df)} hourly bars "
              f"{df.index[0]} -> {df.index[-1]}")
        return df


# ----------------------------------------------------------------------
# Metric helpers
# ----------------------------------------------------------------------
def tstat(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def perf(strat_logret: np.ndarray) -> dict:
    """Equity stats from a series of per-bar strategy log returns."""
    s = strat_logret[np.isfinite(strat_logret)]
    if len(s) == 0:
        return dict(total_return=0.0, sharpe=float("nan"), max_dd=0.0)
    eq = np.exp(np.cumsum(s))
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    sharpe = (s.mean() / s.std(ddof=1) * np.sqrt(HOURS_PER_YEAR)) if s.std(ddof=1) > 0 else float("nan")
    return dict(total_return=float(eq[-1] - 1.0), sharpe=float(sharpe), max_dd=float(dd.min()))


def trade_stats(pos: np.ndarray, ret_next: np.ndarray) -> dict:
    """Group consecutive identical nonzero positions into trades."""
    trades = []
    i, n = 0, len(pos)
    while i < n:
        if pos[i] == 0:
            i += 1
            continue
        j = i
        while j < n and pos[j] == pos[i]:
            j += 1
        seg = ret_next[i:j]                       # next-bar log returns over the hold
        trades.append(pos[i] * float(np.nansum(seg)))
        i = j
    trades = np.array(trades, float)
    if len(trades) == 0:
        return dict(n=0, win=float("nan"), pf=float("nan"), avg_hold=float("nan"))
    gains = trades[trades > 0].sum()
    losses = -trades[trades < 0].sum()
    pf = gains / losses if losses > 0 else float("inf")
    return dict(n=len(trades), win=float((trades > 0).mean()), pf=float(pf),
                avg_ret=float(trades.mean()))


def bucket_edge(top_prob, aligned_all, lo, hi):
    """Aligned next-bar return for bars whose top posterior is in [lo, hi)."""
    m = (top_prob >= lo) & (top_prob < hi) & np.isfinite(aligned_all)
    x = aligned_all[m]
    return len(x), (float(x.mean()) if len(x) else float("nan")), tstat(x)


# ----------------------------------------------------------------------
# Walk-forward
# ----------------------------------------------------------------------
def walk_forward(feats: pd.DataFrame, ret_next: np.ndarray, dirs_fn,
                 min_train=2000, window=3000, refit_every=500, gate=0.875, seed=42):
    """Rolling-window refit. Returns OOS arrays aligned to feats rows.

    For test bar t: model fit on the trailing `window` bars before train_end
    (train_end<=t), scaler on the same slice, filtered posterior from a forward
    pass over [train_start:t]. Causal throughout. Warm-started across folds.
    """
    X = feats.values.astype(float)
    T = len(X)
    pos = np.full(T, np.nan)
    top_prob = np.full(T, np.nan)
    aligned = np.full(T, np.nan)          # sign-aligned next-bar return at gate (pos!=0)
    aligned_ungated = np.full(T, np.nan)  # direction followed regardless of gate

    warm = None
    train_end = min_train
    n_folds = 0
    while train_end < T:
        seg_end = min(train_end + refit_every, T)
        train_start = max(0, train_end - window)
        # --- fit on trailing window only ---
        scaler = Scaler.fit(X[train_start:train_end])
        Xs_train = scaler.transform(X[train_start:train_end])
        n_iter = 120 if warm is None else 50
        model = DiagGaussianHMM(n_states=7, n_iter=n_iter, seed=seed).fit(Xs_train, warm_start=warm)
        warm = model
        dirs = dirs_fn(model, scaler)
        # --- causal filtered posteriors over [train_start:seg_end], use test slice ---
        Xs_all = scaler.transform(X[train_start:seg_end])
        post = model.filtered_posteriors(Xs_all)
        off = train_end - train_start
        seg_pos, seg_state, seg_prob = positions_from_posteriors(
            post[off:], dirs, gate=gate)
        ug_dir = dirs[seg_state]                  # ungated direction
        for k, t in enumerate(range(train_end, seg_end)):
            pos[t] = seg_pos[k]
            top_prob[t] = seg_prob[k]
            if t + 1 < T:
                aligned[t] = seg_pos[k] * ret_next[t] if seg_pos[k] != 0 else np.nan
                aligned_ungated[t] = ug_dir[k] * ret_next[t] if ug_dir[k] != 0 else np.nan
        n_folds += 1
        train_end = seg_end
    print(f"[walk-forward] {n_folds} folds, window={window}, OOS bars {min_train}..{T}")
    return pos, top_prob, aligned, aligned_ungated


def load_features_cached() -> pd.DataFrame:
    """Build features once, cache to CSV so EM iteration doesn't re-download."""
    cache = HERE / "btc_features_cache.csv"
    if cache.exists():
        feats = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"[data] cached features: {len(feats)} rows "
              f"{feats.index[0]} -> {feats.index[-1]}")
        return feats
    feats = build_features(load_btc_hourly())
    feats.to_csv(cache)
    return feats


def main():
    feats = load_features_cached()
    # next-bar log return aligned to feature rows: ret_next[t] = return of bar t+1
    r = feats["returns"].values.astype(float)
    ret_next = np.empty_like(r)
    ret_next[:-1] = r[1:]
    ret_next[-1] = np.nan
    print(f"[features] {len(feats)} rows {feats.index[0]} -> {feats.index[-1]}")

    # --- EM sanity vs shipped model ---
    sc_full = Scaler.fit(feats.values)
    full = DiagGaussianHMM(n_states=7, n_iter=200, seed=42).fit(sc_full.transform(feats.values))
    print(f"\n[EM sanity] my full-data log-lik = {full.loglik_:.1f} "
          f"(shipped = -6951.5; converged={full.converged_})")

    # --- walk-forward OOS ---
    gate = 0.875
    pos, top_prob, aligned, aligned_ung = walk_forward(
        feats, ret_next, state_directions, gate=gate)

    m = np.isfinite(aligned)
    al = aligned[m]
    strat = np.where(np.isfinite(pos) & (pos != 0), pos * ret_next, 0.0)
    strat = strat[np.isfinite(pos)]
    p = perf(strat)
    ts = trade_stats(pos[np.isfinite(pos)].astype(int), ret_next[np.isfinite(pos)])

    print("\n==================  WALK-FORWARD (filtered, gate 7/8)  ==================")
    print(f"Q2 signal edge : aligned next-bar return  mean={al.mean():+.6f}  "
          f"t={tstat(al):+.2f}  n={len(al)}")
    print(f"Q1 trade struct: trades={ts['n']}  win={ts['win']:.3f}  "
          f"PF={ts['pf']:.2f}  avg_trade={ts.get('avg_ret', float('nan')):+.4f}")
    print(f"Equity         : total_return={p['total_return']:+.2%}  "
          f"sharpe={p['sharpe']:+.2f}  maxDD={p['max_dd']:+.2%}")

    print("\n  confidence-bucket monotonicity (aligned next-bar return):")
    for lbl, lo, hi in [("ungated   ", 0.0, 1.01),
                        ("7/8 0.875+", 0.875, 1.01),
                        ("8/8 0.97+ ", 0.97, 1.01)]:
        if lbl.startswith("ungated"):
            x = aligned_ung[np.isfinite(aligned_ung)]
            print(f"    {lbl}: n={len(x):5d}  mean={x.mean():+.6f}  t={tstat(x):+.2f}")
        else:
            n_, mu_, t_ = bucket_edge(top_prob, np.where(np.isfinite(pos) & (pos != 0),
                                                         pos * ret_next, np.nan), lo, hi)
            print(f"    {lbl}: n={n_:5d}  mean={mu_:+.6f}  t={t_:+.2f}")

    # --- leak panel: filtered vs smoothed on one fixed full-data fit ---
    dirs_full = state_directions(full, sc_full)
    Xs = sc_full.transform(feats.values)
    for label, post in [("FILTERED (causal) ", full.filtered_posteriors(Xs)),
                        ("SMOOTHED (lookahd)", full.smoothed_posteriors(Xs))]:
        pf_, _, _ = positions_from_posteriors(post, dirs_full, gate=gate)
        a = np.where(pf_ != 0, pf_ * ret_next, np.nan)
        a = a[np.isfinite(a)]
        print(f"\n[leak panel] {label}: aligned mean={a.mean():+.6f} "
              f"t={tstat(a):+.2f} n={len(a)}  (in-sample fit, illustrative)")

    # --- cross-check with the PROPERLY-CONVERGED shipped hmmlearn model ---
    # Causal filtered test, fixed params. This model was fit on ~this same window,
    # so it has an IN-SAMPLE advantage -> a negative result here is conservative.
    ship, sc_ship = DiagGaussianHMM.from_shipped_json(
        HERE / "external" / "hmm" / "btc_regime_model.json")
    dirs_ship = state_directions(ship, sc_ship)
    post_ship = ship.filtered_posteriors(sc_ship.transform(feats.values))
    sp, _, spprob = positions_from_posteriors(post_ship, dirs_ship, gate=gate)
    a_ship = np.where(sp != 0, sp * ret_next, np.nan)
    a_ship = a_ship[np.isfinite(a_ship)]
    sp_strat = np.where(sp != 0, sp * ret_next, 0.0)
    pp = perf(sp_strat[:-1])
    print(f"\n[shipped-model cross-check | causal filtered, gate 7/8, IN-SAMPLE]")
    print(f"    aligned next-bar return mean={a_ship.mean():+.6f} t={tstat(a_ship):+.2f} "
          f"n={len(a_ship)}")
    print(f"    equity: total_return={pp['total_return']:+.2%} sharpe={pp['sharpe']:+.2f} "
          f"maxDD={pp['max_dd']:+.2%}")

    print("\nCaveats: ~730d ~ one mostly-bull regime; BTC-USD spot != Bitunix perps "
          "(funding/fees/fills); entries modeled at bar close.")


if __name__ == "__main__":
    main()
