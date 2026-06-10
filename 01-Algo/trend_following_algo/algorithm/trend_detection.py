"""Momentum layer: Hull Moving Average trend detection and ATR.

Bug fix #1: the WMA denominator is the triangular weight sum ``n*(n+1)/2``
(equivalently ``weight.sum()``), NOT ``period``. The verbatim v1 spec divided by
``period``, which under-weights and distorts the WMA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def hull_ma(close_prices: pd.Series, period: int = 20) -> pd.Series:
    """Hull Moving Average.

    HMA = WMA(2 * WMA(price, n/2) - WMA(price, n), sqrt(n)).

    Note: the verbatim v1 returns ``2*wma_half - wma_full`` directly (without the
    final sqrt(n) smoothing). We preserve that v1 behavior but with the CORRECT
    WMA weighting (Fix #1).
    """
    close_prices = pd.Series(close_prices).astype(float)

    def wma(series: pd.Series, p: int) -> pd.Series:
        p = max(int(p), 1)
        weight = np.arange(1, p + 1)
        # Fix #1: divide by weight.sum() == p*(p+1)/2, NOT by p.
        return series.rolling(p).apply(
            lambda x: np.dot(x, weight) / weight.sum(), raw=True
        )

    half = max(period // 2, 1)
    wma_half = wma(close_prices, half)
    wma_full = wma(close_prices, period)
    return 2 * wma_half - wma_full


def label_trend(hull: pd.Series) -> np.ndarray:
    """Label trend: +1 when Hull is rising, -1 when falling."""
    hull = pd.Series(hull)
    return np.where(hull > hull.shift(1), 1, -1)


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (simple rolling mean of true range)."""
    high_low = df["high"] - df["low"]
    high_close_prev = np.abs(df["high"] - df["close"].shift(1))
    low_close_prev = np.abs(df["low"] - df["close"].shift(1))
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def hull_slope(hull: pd.Series) -> pd.Series:
    """First difference of the Hull MA (rate of change)."""
    return pd.Series(hull).diff()
