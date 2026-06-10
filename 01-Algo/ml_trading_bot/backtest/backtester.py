"""Vectorized long/flat backtester with transaction costs + walk-forward variant."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler

from .metrics import compute_metrics, equity_from_returns


@dataclass
class BacktestResult:
    equity_curve: pd.Series = field(repr=False)
    returns: pd.Series = field(repr=False)
    positions: pd.Series = field(repr=False)
    metrics: Dict[str, float] = field(default_factory=dict)
    buy_hold_equity: pd.Series = field(repr=False, default=None)
    buy_hold_metrics: Dict[str, float] = field(default_factory=dict)


def _positions_from_proba(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Long (1) when prob >= threshold, else flat (0)."""
    return (np.asarray(proba, dtype=float) >= threshold).astype(int)


def run_backtest(
    prices: pd.Series,
    proba: np.ndarray,
    threshold: float = 0.5,
    cost_bps: float = 5.0,
) -> BacktestResult:
    """Vectorized long/flat backtest.

    ``prices`` and ``proba`` must be aligned over the same bars. A signal at
    bar t is acted on at t+1 (positions shifted) to avoid look-ahead.
    Transaction cost (``cost_bps`` per side) is charged whenever the position
    changes.
    """
    prices = prices.astype(float).reset_index(drop=True)
    proba = np.asarray(proba, dtype=float)
    if len(proba) != len(prices):
        raise ValueError("prices and proba must have equal length")

    market_ret = prices.pct_change().fillna(0.0)

    raw_pos = pd.Series(_positions_from_proba(proba, threshold), index=prices.index)
    # Act on next bar: today's signal -> tomorrow's exposure.
    pos = raw_pos.shift(1).fillna(0.0)

    cost_rate = cost_bps / 10_000.0
    turnover = pos.diff().abs().fillna(pos.abs())
    costs = turnover * cost_rate

    strat_ret = pos * market_ret - costs
    equity = equity_from_returns(strat_ret)

    metrics = compute_metrics(strat_ret, positions=pos)

    bh_equity = equity_from_returns(market_ret)
    bh_metrics = compute_metrics(market_ret)

    return BacktestResult(
        equity_curve=equity, returns=strat_ret, positions=pos,
        metrics=metrics, buy_hold_equity=bh_equity, buy_hold_metrics=bh_metrics,
    )


def walk_forward_backtest(
    X: pd.DataFrame,
    y: pd.Series,
    prices: pd.Series,
    *,
    features: Optional[List[str]] = None,
    threshold: float = 0.5,
    cost_bps: float = 5.0,
    retrain_every: int = 21,
    initial_train: Optional[int] = None,
    params: Optional[Dict] = None,
    random_state: int = 42,
) -> BacktestResult:
    """Walk-forward backtest: periodically retrain on all data seen so far.

    Starting after ``initial_train`` bars, predict the next ``retrain_every``
    bars, then expand the training window and retrain. Scaler is refit each
    retrain on the training window only.
    """
    if features is not None:
        X = X[features]
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True).astype(int)
    prices = prices.reset_index(drop=True).astype(float)

    n = len(X)
    if initial_train is None:
        initial_train = max(int(n * 0.5), 50)
    initial_train = min(initial_train, n - 1)
    params = params or {"n_estimators": 200}

    proba = np.full(n, np.nan)
    start = initial_train
    while start < n:
        end = min(start + retrain_every, n)
        X_tr, y_tr = X.iloc[:start], y.iloc[:start]
        if y_tr.nunique() < 2:
            proba[start:end] = 0.0
            start = end
            continue
        scaler = StandardScaler().fit(X_tr)
        model = LGBMClassifier(random_state=random_state, verbose=-1, **params)
        model.fit(scaler.transform(X_tr), y_tr)
        X_te = X.iloc[start:end]
        proba[start:end] = model.predict_proba(scaler.transform(X_te))[:, 1]
        start = end

    # Restrict backtest to the out-of-sample region.
    oos = slice(initial_train, n)
    bt_prices = prices.iloc[oos].reset_index(drop=True)
    bt_proba = proba[initial_train:n]
    bt_proba = np.nan_to_num(bt_proba, nan=0.0)
    return run_backtest(bt_prices, bt_proba, threshold=threshold, cost_bps=cost_bps)
