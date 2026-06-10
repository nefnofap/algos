"""Performance metrics for backtest evaluation."""

from __future__ import annotations

import numpy as np

HOURS_PER_YEAR = 24 * 365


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
    sharpe = (
        (s.mean() / s.std(ddof=1) * np.sqrt(HOURS_PER_YEAR))
        if s.std(ddof=1) > 0
        else float("nan")
    )
    return dict(
        total_return=float(eq[-1] - 1.0),
        sharpe=float(sharpe),
        max_dd=float(dd.min()),
    )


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
        seg = ret_next[i:j]
        trades.append(pos[i] * float(np.nansum(seg)))
        i = j
    trades = np.array(trades, float)
    if len(trades) == 0:
        return dict(
            n=0, win=float("nan"), pf=float("nan"), avg_hold=float("nan"), avg_ret=float("nan")
        )
    gains = trades[trades > 0].sum()
    losses = -trades[trades < 0].sum()
    pf = gains / losses if losses > 0 else float("inf")
    return dict(
        n=len(trades),
        win=float((trades > 0).mean()),
        pf=float(pf),
        avg_hold=float(np.mean([j - i for i, j in _trade_ranges(pos)])),
        avg_ret=float(trades.mean()),
    )


def _trade_ranges(pos: np.ndarray):
    """Helper to extract (start, end) indices for each trade."""
    ranges = []
    i, n = 0, len(pos)
    while i < n:
        if pos[i] == 0:
            i += 1
            continue
        j = i
        while j < n and pos[j] == pos[i]:
            j += 1
        ranges.append((i, j))
        i = j
    return ranges


def bucket_edge(top_prob, aligned_all, lo, hi):
    """Aligned next-bar return for bars whose top posterior is in [lo, hi)."""
    m = (top_prob >= lo) & (top_prob < hi) & np.isfinite(aligned_all)
    x = aligned_all[m]
    return len(x), (float(x.mean()) if len(x) else float("nan")), tstat(x)
