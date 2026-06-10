"""Shared OHLCV loader + resampler for the cross-strategy backtests.

The canonical in-memory frame is a pandas DataFrame with a tz-naive
``DatetimeIndex`` and lowercase columns ``open, high, low, close, volume``.

Source files are the broker exports in
``summarized results/data/*.csv`` and ``XAU_1h_data.csv``:

    Date;Open;High;Low;Close;Volume
    2004.06.11 07:00;384;384.3;383.3;383.8;44

i.e. semicolon-delimited, date format ``%Y.%m.%d %H:%M``. The loader also
tolerates comma-delimited files with an ISO date column.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

CANON = ["open", "high", "low", "close", "volume"]


def load_ohlcv(
    path: str | Path,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Load a broker CSV into the canonical OHLCV frame.

    ``start`` / ``end`` are ISO date strings (inclusive / exclusive) used to
    slice the index before returning.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    # Sniff the delimiter from the header line.
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
    sep = ";" if header.count(";") >= header.count(",") else ","

    df = pd.read_csv(path, sep=sep)
    # Normalize column names: first column is the timestamp regardless of label.
    cols = {c.lower().strip(): c for c in df.columns}
    date_col = df.columns[0]
    rename = {}
    for canon in CANON:
        if canon in cols:
            rename[cols[canon]] = canon
    df = df.rename(columns=rename)

    # Parse timestamps: try the broker format first, then a generic parse.
    ts = pd.to_datetime(df[date_col], format="%Y.%m.%d %H:%M", errors="coerce")
    if ts.isna().mean() > 0.5:
        ts = pd.to_datetime(df[date_col], errors="coerce")
    df = df.assign(_ts=ts).dropna(subset=["_ts"]).set_index("_ts").sort_index()
    df.index.name = None

    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[[c for c in CANON if c in df.columns]].astype(float)

    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if end is not None:
        df = df[df.index < pd.Timestamp(end)]
    return df


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample canonical OHLCV to a coarser bar (e.g. ``"1h"``, ``"15min"``).

    Left-labelled, left-closed (bar stamped at its open), empty bars dropped.
    """
    agg = {
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }
    out = df.resample(rule, label="left", closed="left").agg(
        {k: v for k, v in agg.items() if k in df.columns}
    )
    return out.dropna(subset=["open", "high", "low", "close"])


def caps(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with capitalized column names (Open/High/Low/Close/Volume).

    The pullback engine (``external/pullback-algo``) expects capitalized columns.
    """
    mapping = {c: c.capitalize() for c in df.columns}
    return df.rename(columns=mapping)
