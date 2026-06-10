"""Performance metrics for a strategy return series.

Every metric here is computed from a 1-D series of *periodic* (daily) strategy
returns. ``compute_metrics`` returns a dict containing all the required keys.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

TRADING_DAYS = 252
_EPS = 1e-12  # volatilities below this are treated as zero (floating-point noise)


def _to_series(returns) -> pd.Series:
    if not isinstance(returns, pd.Series):
        returns = pd.Series(np.asarray(returns, dtype=float))
    return returns.astype(float).fillna(0.0)


def equity_from_returns(returns) -> pd.Series:
    """Cumulative equity curve starting at 1.0."""
    r = _to_series(returns)
    return (1.0 + r).cumprod()


def max_drawdown(equity: pd.Series) -> float:
    """Maximum drawdown (<= 0)."""
    equity = _to_series(equity)
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    return float(dd.min())


def average_drawdown(equity: pd.Series) -> float:
    equity = _to_series(equity)
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    neg = dd[dd < 0]
    return float(neg.mean()) if len(neg) else 0.0


def compute_metrics(returns, *, positions=None, periods_per_year: int = TRADING_DAYS) -> Dict[str, float]:
    """Compute the full metrics dict from periodic returns.

    ``positions`` (optional 0/1 array) enables trade counting / turnover stats.
    """
    r = _to_series(returns)
    n = len(r)
    equity = equity_from_returns(r)

    total_return = float(equity.iloc[-1] - 1.0) if n else 0.0
    years = n / periods_per_year if n else 0.0

    if years > 0 and equity.iloc[-1] > 0:
        cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0)
    else:
        cagr = 0.0

    mean = float(r.mean()) if n else 0.0
    std = float(r.std(ddof=1)) if n > 1 else 0.0
    if std < _EPS:
        std = 0.0
    annual_vol = std * np.sqrt(periods_per_year)
    ann_return = mean * periods_per_year

    sharpe = (ann_return / annual_vol) if annual_vol > _EPS else 0.0

    downside = r[r < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    downside_annual = downside_std * np.sqrt(periods_per_year)
    sortino = (ann_return / downside_annual) if downside_annual > _EPS else 0.0

    mdd = max_drawdown(equity)
    avg_dd = average_drawdown(equity)
    calmar = (cagr / abs(mdd)) if mdd < 0 else 0.0

    gains = r[r > 0].sum()
    losses = r[r < 0].sum()
    profit_factor = float(gains / abs(losses)) if losses < 0 else float("inf") if gains > 0 else 0.0

    win_rate = float((r > 0).sum() / (r != 0).sum()) if (r != 0).sum() > 0 else 0.0

    skew = float(r.skew()) if n > 2 else 0.0
    kurt = float(r.kurtosis()) if n > 3 else 0.0
    best_day = float(r.max()) if n else 0.0
    worst_day = float(r.min()) if n else 0.0

    # --- trade counting ---
    if positions is not None:
        pos = pd.Series(np.asarray(positions, dtype=float)).fillna(0.0).reset_index(drop=True)
        prev = pos.shift(1).fillna(0.0)
        # a "trade" = entering a long (0 -> 1)
        trades = int(((prev == 0) & (pos == 1)).sum())
    else:
        trades = int((r != 0).sum())

    weeks = n / 5.0 if n else 0.0
    trades_per_week = float(trades / weeks) if weeks > 0 else 0.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_vol": float(annual_vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": float(mdd),
        "avg_drawdown": float(avg_dd),
        "win_rate": win_rate,
        "profit_factor": float(profit_factor),
        "skew": skew,
        "kurtosis": kurt,
        "best_day": best_day,
        "worst_day": worst_day,
        "trades": trades,
        "trades_per_week": trades_per_week,
        "n_periods": int(n),
    }


METRIC_KEYS = [
    "total_return", "cagr", "annual_vol", "sharpe", "sortino", "calmar",
    "max_drawdown", "avg_drawdown", "win_rate", "profit_factor", "skew",
    "kurtosis", "best_day", "worst_day", "trades", "trades_per_week", "n_periods",
]
