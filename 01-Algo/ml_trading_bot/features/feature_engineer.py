"""Feature engineering: 28 technical indicators + target label.

All indicators use the *corrected* ``ta`` API calls from the bug-fix changelog:
  - ChaikinMoneyFlowIndicator(...).chaikin_money_flow()  (not VolumenIndicator)
  - Close.rolling(20).std()                              (not ta StandardDeviation)
  - CCIIndicator(high, low, close, window=20).cci()
  - AverageTrueRange(...).average_true_range()           (object used correctly)
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import CCIIndicator, EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import ChaikinMoneyFlowIndicator, OnBalanceVolumeIndicator

# The exact set of 28 engineered feature columns (raw OHLCV + indicators).
FEATURE_COLUMNS: List[str] = [
    # raw OHLCV (5)
    "Open", "High", "Low", "Close", "Volume",
    # momentum (5)
    "RSI_14", "MACD", "MACD_signal", "MACD_diff", "CCI_20",
    # trend (7)
    "SMA_10", "SMA_20", "SMA_50", "SMA_200", "EMA_10", "EMA_20", "EMA_50",
    # volatility (7)
    "BB_high", "BB_low", "BB_mid", "BB_width", "BB_pband", "ATR_14", "STD_20",
    # volume (2)
    "CMF_20", "OBV",
    # derived (2)
    "daily_return", "volume_change",
]

TARGET_COL = "target"


class FeatureEngineer:
    """Builds the 28-feature matrix and the binary direction target."""

    def __init__(self, forward_days: int = 5):
        self.forward_days = forward_days
        self.feature_columns = list(FEATURE_COLUMNS)

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with all 28 feature columns added."""
        out = df.copy()
        high, low, close, volume = out["High"], out["Low"], out["Close"], out["Volume"]

        # --- momentum ---
        out["RSI_14"] = RSIIndicator(close=close, window=14).rsi()
        macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
        out["MACD"] = macd.macd()
        out["MACD_signal"] = macd.macd_signal()
        out["MACD_diff"] = macd.macd_diff()
        out["CCI_20"] = CCIIndicator(high=high, low=low, close=close, window=20).cci()

        # --- trend ---
        out["SMA_10"] = SMAIndicator(close=close, window=10).sma_indicator()
        out["SMA_20"] = SMAIndicator(close=close, window=20).sma_indicator()
        out["SMA_50"] = SMAIndicator(close=close, window=50).sma_indicator()
        out["SMA_200"] = SMAIndicator(close=close, window=200).sma_indicator()
        out["EMA_10"] = EMAIndicator(close=close, window=10).ema_indicator()
        out["EMA_20"] = EMAIndicator(close=close, window=20).ema_indicator()
        out["EMA_50"] = EMAIndicator(close=close, window=50).ema_indicator()

        # --- volatility ---
        bb = BollingerBands(close=close, window=20, window_dev=2)
        out["BB_high"] = bb.bollinger_hband()
        out["BB_low"] = bb.bollinger_lband()
        out["BB_mid"] = bb.bollinger_mavg()
        out["BB_width"] = bb.bollinger_wband()
        out["BB_pband"] = bb.bollinger_pband()
        out["ATR_14"] = AverageTrueRange(
            high=high, low=low, close=close, window=14
        ).average_true_range()
        out["STD_20"] = close.rolling(20).std()

        # --- volume ---
        out["CMF_20"] = ChaikinMoneyFlowIndicator(
            high=high, low=low, close=close, volume=volume, window=20
        ).chaikin_money_flow()
        out["OBV"] = OnBalanceVolumeIndicator(
            close=close, volume=volume
        ).on_balance_volume()

        # --- derived ---
        out["daily_return"] = close.pct_change()
        out["volume_change"] = volume.pct_change()

        # Guard against inf from pct_change on zero bases.
        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ``future_price`` and binary ``target`` (1 if price rises ahead)."""
        out = df.copy()
        out["future_price"] = out["Close"].shift(-self.forward_days)
        out[TARGET_COL] = (out["future_price"] > out["Close"]).astype(int)
        return out

    def build(self, df: pd.DataFrame):
        """Full pipeline: indicators -> target -> dropna.

        Returns (clean_df, X, y) where X holds the 28 feature columns and y the
        binary target. The last ``forward_days`` rows are dropped (no label).
        """
        feat = self.add_technical_indicators(df)
        feat = self.create_target_variable(feat)

        # Drop the trailing rows whose future_price is unknown, then any NaNs
        # left by indicator warm-up windows.
        feat = feat.iloc[: -self.forward_days] if self.forward_days > 0 else feat
        feat = feat.dropna(subset=self.feature_columns + [TARGET_COL]).copy()

        X = feat[self.feature_columns].copy()
        y = feat[TARGET_COL].astype(int).copy()
        return feat, X, y
