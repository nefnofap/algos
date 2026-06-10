"""v3 data layer. Pulls REAL tradable vol ETPs + VIX term structure from Yahoo
and caches. Hard-fails on insufficient real data (no synthetic fallback)."""
from __future__ import annotations
import os
import pandas as pd
import yfinance as yf

CACHE = os.path.join(os.path.dirname(__file__), "data_cache_v3.csv")
TICKERS = {
    "vxx": "VXX",       # long-vol ETN (decays in contango) — primary tradable
    "svxy": "SVXY",     # short-vol ETF (-0.5x) — inverse exposure
    "spx": "^GSPC",
    "vix": "^VIX",
    "vix3m": "^VIX3M",  # 3-month VIX for term-structure signal
    "vvix": "^VVIX",    # vol-of-vol, used as a spike circuit-breaker
}


def load_v3(start: str = "2018-01-25", end: str = "2025-12-31") -> pd.DataFrame:
    if os.path.exists(CACHE):
        df = pd.read_csv(CACHE, index_col=0, parse_dates=True)
        if df.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=20):
            return df
    raw = yf.download(list(TICKERS.values()), start=start, end=end,
                      progress=False, auto_adjust=True)["Close"]
    out = {}
    for col, tk in TICKERS.items():
        out[col] = raw[tk]
    df = pd.DataFrame(out).dropna()
    if len(df) < 1000:
        raise RuntimeError(f"Only {len(df)} rows of REAL data — refusing to proceed.")
    df.to_csv(CACHE)
    return df


if __name__ == "__main__":
    df = load_v3()
    print(f"Loaded {len(df)} REAL days: {df.index.min().date()} -> {df.index.max().date()}")
    print(df.describe().round(2))
    # sanity: VXX should bleed, term structure mostly contango
    vxx_drift = df["vxx"].pct_change().mean() * 252 * 100
    contango = (df["vix"] / df["vix3m"] < 1.0).mean() * 100
    print(f"\nVXX annualized drift: {vxx_drift:.1f}%  (negative = short-vol carry)")
    print(f"Days in contango (VIX<VIX3M): {contango:.1f}%")
