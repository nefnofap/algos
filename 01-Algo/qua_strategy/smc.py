"""Smart-Money-Concept primitives shared by the qua (QML) and liq-strat ports.

These mirror the TradingView Pine v6 built-ins the two strategies rely on:

  * ``ta.atr``        -> :func:`atr` (Wilder RMA of true range)
  * ``ta.pivothigh``  -> :func:`pivot_high` / :func:`pivot_low`
  * 3-bar FVG         -> :func:`fair_value_gaps`
  * range overlap     -> :func:`overlap`

Pivots are *confirmed* ``right`` bars after they form (exactly like Pine, where
``ta.pivothigh(left, right)`` returns a value only ``right`` bars late). Each
function returns plain numpy arrays aligned to the input bars so a strategy can
walk bars and read "what was confirmed as of bar i" without lookahead.

Pure numpy. Tie handling: a pivot must be **strictly** higher (lower) than every
bar in its left and right windows — adequate for FX/metals where exact ties on
floats are vanishingly rare, and it avoids double-counting plateaus.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Wilder true range. TR[0] = high[0]-low[0]."""
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    close = np.asarray(close, float)
    prev_close = np.empty_like(close)
    prev_close[0] = close[0]
    prev_close[1:] = close[:-1]
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    tr[0] = high[0] - low[0]
    return tr


def rma(x: np.ndarray, period: int) -> np.ndarray:
    """Wilder's smoothed moving average (Pine ``ta.rma``)."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    if x.size == 0:
        return out
    alpha = 1.0 / period
    # Seed with the simple average of the first `period` values.
    if x.size < period:
        out[:] = np.cumsum(x) / (np.arange(x.size) + 1)
        return out
    seed = x[:period].mean()
    out[period - 1] = seed
    acc = seed
    for i in range(period, x.size):
        acc = (x[i] - acc) * alpha + acc
        out[i] = acc
    return out


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
        period: int = 14) -> np.ndarray:
    """Average true range (Pine ``ta.atr`` = RMA of true range)."""
    return rma(true_range(high, low, close), period)


def sma(x: np.ndarray, period: int) -> np.ndarray:
    """Simple moving average aligned right (NaN until ``period`` samples)."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    if x.size < period or period <= 0:
        return out
    csum = np.cumsum(np.insert(x, 0, 0.0))
    out[period - 1:] = (csum[period:] - csum[:-period]) / period
    return out


def pivot_high(high: np.ndarray, left: int, right: int) -> np.ndarray:
    """Confirmed pivot highs, value placed at the **confirmation** bar.

    Returns an array ``conf`` where ``conf[j]`` is the pivot price if a pivot
    high centered at bar ``j-right`` is confirmed at bar ``j``, else NaN. This
    matches Pine's ``ta.pivothigh`` timing (value available ``right`` bars late).
    """
    high = np.asarray(high, float)
    n = high.size
    conf = np.full(n, np.nan)
    for c in range(left, n - right):
        v = high[c]
        if np.all(v > high[c - left:c]) and np.all(v > high[c + 1:c + right + 1]):
            conf[c + right] = v
    return conf


def pivot_low(low: np.ndarray, left: int, right: int) -> np.ndarray:
    """Confirmed pivot lows (see :func:`pivot_high`)."""
    low = np.asarray(low, float)
    n = low.size
    conf = np.full(n, np.nan)
    for c in range(left, n - right):
        v = low[c]
        if np.all(v < low[c - left:c]) and np.all(v < low[c + 1:c + right + 1]):
            conf[c + right] = v
    return conf


class FVG(NamedTuple):
    top: float
    bot: float
    bar: int       # index of the middle bar of the 3-bar pattern
    bullish: bool


def fair_value_gaps(high: np.ndarray, low: np.ndarray,
                    atr_arr: np.ndarray, min_atr_mult: float = 0.10):
    """Detect 3-bar fair value gaps, confirmed on the third bar.

    Bearish FVG at bar i:  ``high[i-1] < low[i-3]`` (gap = low[i-3]-high[i-1]).
    Bullish FVG at bar i:  ``low[i-1]  > high[i-3]`` (gap = low[i-1]-high[i-3]).
    The gap must be >= ``min_atr_mult * atr[i]``.

    Returns a list indexed by bar of the most-recent FVG *confirmed at that bar*
    (or None). Mirrors the Pine block that stamps ``fvgBearX = bar_index - 1``.
    """
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    n = high.size
    out: list[FVG | None] = [None] * n
    for i in range(3, n):
        thresh = (atr_arr[i] if np.isfinite(atr_arr[i]) else 0.0) * min_atr_mult
        # bearish: bar i-1 high below bar i-3 low
        if high[i - 1] < low[i - 3] and (low[i - 3] - high[i - 1]) >= thresh:
            out[i] = FVG(top=low[i - 3], bot=high[i - 1], bar=i - 1, bullish=False)
        # bullish: bar i-1 low above bar i-3 high
        elif low[i - 1] > high[i - 3] and (low[i - 1] - high[i - 3]) >= thresh:
            out[i] = FVG(top=low[i - 1], bot=high[i - 3], bar=i - 1, bullish=True)
    return out


def overlap(a1: float, a2: float, b1: float, b2: float) -> bool:
    """True if price ranges [min..max] of (a1,a2) and (b1,b2) intersect."""
    return min(a1, a2) <= max(b1, b2) and max(a1, a2) >= min(b1, b2)


def wick_ratio(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(upper_wick + lower_wick) / range, 0 where range == 0 (Pine SoW input)."""
    o, h, l, c = (np.asarray(x, float) for x in (o, h, l, c))
    rng = h - l
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    out = np.where(rng > 0, (upper + lower) / np.where(rng > 0, rng, 1.0), 0.0)
    return out
