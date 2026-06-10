"""Data layer for the institutional evaluation. Pulls REAL SPX/VIX from Yahoo
and caches to CSV. Hard-fails (no synthetic fallback) so the evaluation can
never silently run on fake data."""
from __future__ import annotations
import os
import pandas as pd
import yfinance as yf

CACHE = os.path.join(os.path.dirname(__file__), "data_cache.csv")


def load_real(start: str = "2018-06-01", end: str = "2025-12-31") -> pd.DataFrame:
    if os.path.exists(CACHE):
        df = pd.read_csv(CACHE, index_col=0, parse_dates=True)
        if df.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=10):
            return df
    raw = yf.download(["^GSPC", "^VIX"], start=start, end=end,
                      progress=False, auto_adjust=True)
    spx = raw["Close"]["^GSPC"].dropna()
    vix = raw["Close"]["^VIX"].dropna()
    common = spx.index.intersection(vix.index)
    df = pd.DataFrame({"spx": spx.loc[common], "vix": vix.loc[common]})
    if len(df) < 1000:
        raise RuntimeError(f"Only {len(df)} rows of REAL data — refusing to proceed.")
    df.to_csv(CACHE)
    return df


if __name__ == "__main__":
    df = load_real()
    print(f"Loaded {len(df)} REAL trading days: {df.index.min().date()} -> {df.index.max().date()}")
    print(df.describe().round(2))
