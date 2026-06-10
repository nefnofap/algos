"""Data loading — yfinance primary with local CSV fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_prices(
    ticker: str = "BTC-USD",
    period: str = "730d",
    interval: str = "1h",
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """Download OHLCV from Yahoo Finance, resample/clean, and cache locally.

    Falls back to a local CSV if yfinance is unavailable.
    """
    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{ticker.replace('-', '_')}_{interval}.csv"
        if cache_path.exists():
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            print(f"[data] cached: {len(df)} {interval} bars {df.index[0]} -> {df.index[-1]}")
            return df

    try:
        import yfinance as yf

        df = yf.download(
            ticker, period=period, interval=interval,
            auto_adjust=True, progress=False,
        )
        if df is None or df.empty:
            raise RuntimeError("empty response")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        print(f"[data] yfinance {ticker}: {len(df)} {interval} bars "
              f"{df.index[0]} -> {df.index[-1]}")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_path)
        return df
    except Exception as exc:
        print(f"[data] yfinance unavailable ({exc}); trying local fallback")
        return _local_fallback(ticker, interval)


def _local_fallback(ticker: str, interval: str) -> pd.DataFrame:
    """Try to find a matching local CSV in common locations."""
    here = Path(__file__).resolve().parent.parent.parent
    candidates = [
        here / "summarized results" / "data" / f"{ticker.replace('-', '')}_{interval}.csv",
        here / "summarized results" / "data" / f"{ticker.replace('-', '')}_5m.csv",
        here / "summarized results" / "data" / "BTCUSD_5m.csv",
    ]
    for csv_path in candidates:
        if csv_path.exists():
            print(f"[data] loading local fallback: {csv_path}")
            raw = pd.read_csv(csv_path)
            tcol = [c for c in raw.columns if c.lower() in ("time", "timestamp", "date", "datetime")][0]
            raw[tcol] = pd.to_datetime(raw[tcol])
            raw = raw.set_index(tcol)
            raw.columns = [c.capitalize() for c in raw.columns]
            if "5m" in csv_path.name and interval != "5m":
                df = raw.resample(interval).agg({
                    "Open": "first", "High": "max", "Low": "min",
                    "Close": "last", "Volume": "sum",
                }).dropna()
            else:
                df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
            print(f"[data] local: {len(df)} {interval} bars {df.index[0]} -> {df.index[-1]}")
            return df

    raise FileNotFoundError(
        f"No local fallback data found for {ticker} {interval}. "
        f"Checked: {'; '.join(str(c) for c in candidates)}"
    )
