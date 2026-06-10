"""Position sizing via ATR-based stops.

Account equity is normalized to 1.0. Position size is computed as a
leverage multiplier: risk_amount / stop_distance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder-style Average True Range.

    True Range = max(high-low, |high-prev_close|, |low-prev_close|)
    ATR is an EMA of TR with smoothing factor alpha = 1/period.
    """
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def compute_position_size(
    close: float | np.ndarray,
    atr: float | np.ndarray,
    risk_pct: float = 0.0015,
    atr_multiplier: float = 1.5,
    max_leverage: float = 3.0,
) -> float | np.ndarray:
    """Position size as a fraction of account equity.

    size = risk_pct / (atr * atr_multiplier / close)

    Capped at max_leverage to avoid extreme sizes on low-vol bars.
    Returns 0 if ATR is zero or NaN.
    """
    stop_dist = atr * atr_multiplier
    stop_pct = stop_dist / close
    size = np.where(
        (stop_pct > 1e-12) & np.isfinite(stop_pct),
        risk_pct / stop_pct,
        0.0,
    )
    size = np.clip(size, 0.0, max_leverage)
    return size
