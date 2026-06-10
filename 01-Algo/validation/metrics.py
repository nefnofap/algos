"""
Risk / return metrics for a strategy's per-period return stream.

All functions take a 1-D sequence of *period returns* (e.g. per-trade or per-bar
fractional P&L, like 0.012 for +1.2%). `periods_per_year` annualizes — use 252
for daily bars, 52 for weekly, or the trade frequency for per-trade returns.

Pure numpy. pandas Series are accepted (converted via np.asarray).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _arr(returns) -> np.ndarray:
    a = np.asarray(returns, dtype=float).ravel()
    return a[np.isfinite(a)]


def equity_from_returns(returns, initial: float = 1.0) -> np.ndarray:
    """Compounded equity curve from period returns."""
    r = _arr(returns)
    return initial * np.cumprod(1.0 + r)


def returns_from_equity(equity) -> np.ndarray:
    """Period returns from an equity curve."""
    e = np.asarray(equity, dtype=float).ravel()
    e = e[np.isfinite(e)]
    if e.size < 2:
        return np.array([])
    return e[1:] / e[:-1] - 1.0


def sharpe_ratio(returns, periods_per_year: int = 252,
                 risk_free: float = 0.0) -> float:
    """Annualized Sharpe. risk_free is a per-period rate."""
    r = _arr(returns) - risk_free
    if r.size < 2:
        return 0.0
    sd = r.std(ddof=1)
    if sd < _EPS:
        return 0.0
    return (r.mean() / sd) * np.sqrt(periods_per_year)


def sortino_ratio(returns, periods_per_year: int = 252,
                  target: float = 0.0) -> float:
    """Annualized Sortino (downside-deviation denominator)."""
    r = _arr(returns) - target
    if r.size < 2:
        return 0.0
    downside = r[r < 0.0]
    if downside.size == 0:
        return float("inf") if r.mean() > 0 else 0.0
    dd = np.sqrt(np.mean(downside ** 2))
    if dd < _EPS:
        return 0.0
    return (r.mean() / dd) * np.sqrt(periods_per_year)


def drawdown_series(returns) -> np.ndarray:
    """Drawdown at each period (<= 0), from the compounded equity curve."""
    eq = equity_from_returns(returns)
    if eq.size == 0:
        return np.array([])
    peak = np.maximum.accumulate(eq)
    return eq / peak - 1.0


def max_drawdown(returns) -> float:
    """Maximum drawdown as a negative fraction (e.g. -0.23 = -23%)."""
    dd = drawdown_series(returns)
    return float(dd.min()) if dd.size else 0.0


def avg_drawdown(returns) -> float:
    """Mean of the drawdown series (<= 0)."""
    dd = drawdown_series(returns)
    return float(dd.mean()) if dd.size else 0.0


def pain_index(returns) -> float:
    """Mean absolute drawdown (>= 0) — Zephyr Pain Index."""
    dd = drawdown_series(returns)
    return float(np.mean(np.abs(dd))) if dd.size else 0.0


def cagr(returns, periods_per_year: int = 252) -> float:
    """Compound annual growth rate from period returns."""
    r = _arr(returns)
    if r.size == 0:
        return 0.0
    total_growth = float(np.prod(1.0 + r))
    if total_growth <= 0.0:
        return -1.0
    years = r.size / periods_per_year
    if years <= 0:
        return 0.0
    return total_growth ** (1.0 / years) - 1.0


def annual_volatility(returns, periods_per_year: int = 252) -> float:
    r = _arr(returns)
    if r.size < 2:
        return 0.0
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def calmar_ratio(returns, periods_per_year: int = 252) -> float:
    """CAGR / |max drawdown|."""
    mdd = abs(max_drawdown(returns))
    if mdd < _EPS:
        return 0.0
    return cagr(returns, periods_per_year) / mdd


def total_return(returns) -> float:
    r = _arr(returns)
    if r.size == 0:
        return 0.0
    return float(np.prod(1.0 + r) - 1.0)


def win_rate(returns) -> float:
    r = _arr(returns)
    if r.size == 0:
        return 0.0
    return float(np.mean(r > 0.0))


def profit_factor(returns) -> float:
    r = _arr(returns)
    gains = r[r > 0].sum()
    losses = -r[r < 0].sum()
    if losses < _EPS:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def skewness(returns) -> float:
    r = _arr(returns)
    if r.size < 3:
        return 0.0
    sd = r.std(ddof=0)
    if sd < _EPS:
        return 0.0
    return float(np.mean(((r - r.mean()) / sd) ** 3))


def kurtosis(returns, excess: bool = True) -> float:
    """Kurtosis; excess=True subtracts 3 (normal -> 0)."""
    r = _arr(returns)
    if r.size < 4:
        return 0.0
    sd = r.std(ddof=0)
    if sd < _EPS:
        return 0.0
    k = float(np.mean(((r - r.mean()) / sd) ** 4))
    return k - 3.0 if excess else k


def evaluate_returns(returns, periods_per_year: int = 252,
                     trades_per_year: float | None = None) -> dict:
    """
    Full metric dictionary for a return stream.

    `trades_per_year` is informational (used to estimate trades_per_week when the
    returns are per-trade). If None it's left as None.
    """
    r = _arr(returns)
    n = int(r.size)
    out = {
        "n_periods": n,
        "total_return": total_return(r),
        "cagr": cagr(r, periods_per_year),
        "annual_volatility": annual_volatility(r, periods_per_year),
        "sharpe": sharpe_ratio(r, periods_per_year),
        "sortino": sortino_ratio(r, periods_per_year),
        "calmar": calmar_ratio(r, periods_per_year),
        "max_drawdown": max_drawdown(r),
        "avg_drawdown": avg_drawdown(r),
        "pain_index": pain_index(r),
        "win_rate": win_rate(r),
        "profit_factor": profit_factor(r),
        "skew": skewness(r),
        "kurtosis": kurtosis(r),
        "best_period": float(r.max()) if n else 0.0,
        "worst_period": float(r.min()) if n else 0.0,
        "mean_return": float(r.mean()) if n else 0.0,
    }
    if trades_per_year is not None:
        out["trades_per_week"] = trades_per_year / 52.0
    return out


def evaluate_equity(equity, periods_per_year: int = 252) -> dict:
    """Convenience: evaluate metrics directly from an equity curve."""
    return evaluate_returns(returns_from_equity(equity), periods_per_year)
