"""Multi-instrument yfinance loader with CSV caching.

NOTE on resolution: yfinance caps intraday history — ~60d for 5m, ~730d for
1h, unlimited for 1d. A true 2020-2023 5m window (SPEC sec.12) is NOT available
here; for that we'd need a CSV vendor like orb_strategy's historicaldata repo.
"""
from __future__ import annotations
import os
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def _cache_path(ticker: str, interval: str) -> str:
    safe = ticker.replace("=", "_").replace("^", "_")
    return os.path.join(DATA_DIR, f"{safe}_{interval}.csv")


def load(ticker: str, interval: str = "5m", period: str = "60d",
         refresh: bool = False) -> pd.DataFrame:
    """Return OHLCV with a tz-naive DatetimeIndex and columns
    open, high, low, close, volume. Cached to data/ as CSV."""
    path = _cache_path(ticker, interval)
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if len(df) > 0:
            return df
    raw = yf.download(ticker, period=period, interval=interval,
                      auto_adjust=True, progress=False, threads=False)
    if raw is None or len(raw) == 0:
        raise RuntimeError(f"No data for {ticker} ({interval}/{period})")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    ix = pd.to_datetime(raw.index)
    if ix.tz is not None:
        ix = ix.tz_localize(None)
    raw.index = ix
    raw = raw.dropna()
    raw.to_csv(path)
    return raw
