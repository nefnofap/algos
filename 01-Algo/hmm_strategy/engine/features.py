"""Feature engineering for HMM regime detection.

The 3 stationary features must match the definition in the original
regime_detection.py so that a model fit here is comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the 3 stationary features the HMM trains on.

    df must have columns Open/High/Low/Close/Volume (yfinance style).
    Returns a DataFrame[returns, range, volume_change] with NaNs dropped.
    """
    feats = pd.DataFrame(index=df.index)
    feats["returns"] = np.log(df["Close"]).diff()
    feats["range"] = (df["High"] - df["Low"]) / df["Close"]
    vol = df["Volume"].replace(0, np.nan).ffill()
    feats["volume_change"] = np.log(vol).diff()
    feats = feats.replace([np.inf, -np.inf], np.nan).dropna()
    return feats
