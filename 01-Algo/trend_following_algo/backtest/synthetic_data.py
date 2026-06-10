"""Standalone synthetic OHLCV data generation (no network required).

Generates alternating trending and ranging regimes so the SMO algorithm has both
out-of-balance (trend) and in-balance (range) conditions to react to.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_ohlcv(
    n_bars: int = 2000,
    seed: int = 42,
    start_price: float = 100.0,
    base_vol: float = 0.004,
) -> pd.DataFrame:
    """Generate ~n_bars of synthetic OHLCV with trending + ranging regimes.

    Returns a DataFrame indexed by a DatetimeIndex with columns
    open, high, low, close, volume.
    """
    rng = np.random.default_rng(seed)

    closes = np.empty(n_bars, dtype=float)
    price = start_price

    # Build a regime schedule: alternate trend (up/down) and range blocks.
    regimes: list[tuple[str, int]] = []
    i = 0
    direction = 1
    while i < n_bars:
        if (len(regimes) % 2) == 0:
            length = int(rng.integers(60, 140))
            regimes.append(("trend" if direction > 0 else "trend_down", length))
            direction *= -1
        else:
            length = int(rng.integers(40, 100))
            regimes.append(("range", length))
        i += length

    drift_schedule = np.zeros(n_bars, dtype=float)
    vol_schedule = np.full(n_bars, base_vol, dtype=float)
    pos = 0
    sign = 1
    for kind, length in regimes:
        end = min(pos + length, n_bars)
        if kind == "trend":
            drift_schedule[pos:end] = base_vol * 0.9
            vol_schedule[pos:end] = base_vol
        elif kind == "trend_down":
            drift_schedule[pos:end] = -base_vol * 0.9
            vol_schedule[pos:end] = base_vol
        else:  # range
            drift_schedule[pos:end] = 0.0
            vol_schedule[pos:end] = base_vol * 0.6
        pos = end
        if pos >= n_bars:
            break

    for t in range(n_bars):
        shock = rng.normal(drift_schedule[t], vol_schedule[t])
        price *= (1.0 + shock)
        closes[t] = price

    # Build OHLC around the close path.
    opens = np.empty(n_bars, dtype=float)
    highs = np.empty(n_bars, dtype=float)
    lows = np.empty(n_bars, dtype=float)
    volumes = np.empty(n_bars, dtype=float)

    prev_close = start_price
    for t in range(n_bars):
        o = prev_close
        c = closes[t]
        intrabar = abs(rng.normal(0, vol_schedule[t])) * c + 1e-9
        hi = max(o, c) + intrabar
        lo = min(o, c) - intrabar
        opens[t] = o
        highs[t] = hi
        lows[t] = lo
        # Volume higher on bigger moves (trend bars).
        volumes[t] = float(1000 + abs(c - o) / max(c, 1e-9) * 250000 + rng.uniform(0, 500))
        prev_close = c

    index = pd.date_range("2020-01-01", periods=n_bars, freq="h")
    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=index,
    )
    return df
