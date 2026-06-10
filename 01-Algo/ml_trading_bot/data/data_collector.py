"""OHLCV data collection: yfinance wrapper with a synthetic GBM fallback.

The synthetic generator lets the entire pipeline (and the test suite) run
end-to-end with no network access.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _period_to_days(period: str) -> int:
    """Translate a yfinance-style period string into a number of calendar days."""
    period = str(period).strip().lower()
    table = {"1d": 1, "5d": 5, "1mo": 30, "3mo": 91, "6mo": 182,
             "1y": 365, "2y": 730, "5y": 1825, "10y": 3650, "max": 3650}
    if period in table:
        return table[period]
    # patterns like "5y", "18mo", "250d"
    try:
        if period.endswith("mo"):
            return int(float(period[:-2]) * 30)
        if period.endswith("y"):
            return int(float(period[:-1]) * 365)
        if period.endswith("d"):
            return int(float(period[:-1]))
    except ValueError:
        pass
    return 1825


def generate_synthetic_ohlcv(
    period: str = "5y",
    *,
    seed: int = 42,
    start_price: float = 100.0,
    mu: float = 0.07,
    sigma: float = 0.20,
    autocorr: float = 0.15,
) -> pd.DataFrame:
    """Geometric Brownian Motion with mild return autocorrelation.

    Produces a deterministic (given seed) OHLCV frame on business days.
    """
    n_days = _period_to_days(period)
    n_bars = max(int(n_days * 252 / 365), 300)  # ~252 trading days/yr, floor 300

    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    drift = (mu - 0.5 * sigma ** 2) * dt
    vol = sigma * np.sqrt(dt)

    # AR(1)-flavoured shocks: today's shock partly echoes yesterday's.
    raw = rng.standard_normal(n_bars)
    shocks = np.empty(n_bars)
    shocks[0] = raw[0]
    for i in range(1, n_bars):
        shocks[i] = autocorr * shocks[i - 1] + np.sqrt(1 - autocorr ** 2) * raw[i]

    log_rets = drift + vol * shocks
    close = start_price * np.exp(np.cumsum(log_rets))

    # Build OHLC around the close path.
    prev_close = np.concatenate([[start_price], close[:-1]])
    open_ = prev_close * (1 + rng.normal(0, vol * 0.3, n_bars))
    intraday = np.abs(rng.normal(0, vol, n_bars)) * close
    high = np.maximum.reduce([open_, close, prev_close]) + intraday
    low = np.minimum.reduce([open_, close, prev_close]) - intraday
    low = np.maximum(low, 0.01)  # keep positive

    base_vol = 1_000_000
    volume = (base_vol * (1 + np.abs(rng.normal(0, 0.5, n_bars)))
              * (1 + 5 * np.abs(log_rets))).astype(np.int64)

    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_bars)
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )
    df.index.name = "Date"
    return df


def _download_yfinance(ticker: str, period: str) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so offline use never needs it

    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    # yfinance may return a MultiIndex column frame for a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[[c for c in OHLCV_COLS if c in df.columns]].copy()
    missing = [c for c in OHLCV_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"yfinance data missing columns: {missing}")
    df = df.dropna()
    if df.empty:
        raise ValueError(f"yfinance data empty after dropna for {ticker}")
    df.index.name = "Date"
    return df


def get_ohlcv(ticker: str = "SPY", period: str = "5y", synthetic: bool = False) -> pd.DataFrame:
    """Return an OHLCV DataFrame for ``ticker``.

    If ``synthetic`` is True, or if yfinance fails / is unavailable, fall back
    to a deterministic synthetic series so the pipeline always runs.
    """
    if synthetic:
        return generate_synthetic_ohlcv(period=period, seed=abs(hash(ticker)) % (2 ** 32))

    try:
        return _download_yfinance(ticker, period)
    except Exception as exc:  # network down, throttled, lib missing, etc.
        warnings.warn(
            f"yfinance fetch failed ({exc!r}); falling back to synthetic data.",
            RuntimeWarning,
            stacklevel=2,
        )
        return generate_synthetic_ohlcv(period=period, seed=abs(hash(ticker)) % (2 ** 32))
