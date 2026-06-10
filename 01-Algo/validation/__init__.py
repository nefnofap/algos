"""
Shared validation harness for the 01-Algo strategies.

Pure-Python + numpy. No scipy/pandas required (pandas Series are accepted and
converted). The four strategy projects all asked for the same validation suite
and none finished it — this is the single shared implementation.

Modules:
    metrics   risk/return metrics (Sharpe, Sortino, Calmar, drawdowns, ...)
    psr_dsr   Probabilistic & Deflated Sharpe Ratio (Bailey & Lopez de Prado)
    pbo       Probability of Backtest Overfitting via CSCV
    cpcv      Combinatorial Purged Cross-Validation splitter
    splits    IS/OOS split helpers
    report    consolidated report (dict + pretty table + JSON)
"""

from .metrics import (
    evaluate_returns,
    evaluate_equity,
    returns_from_equity,
    equity_from_returns,
    sharpe_ratio,
    sortino_ratio,
    calmar_ratio,
    cagr,
    max_drawdown,
    drawdown_series,
)
from .psr_dsr import (
    probabilistic_sharpe_ratio,
    deflated_sharpe_ratio,
    min_track_record_length,
    expected_max_sharpe,
)
from .pbo import probability_of_backtest_overfitting, pbo_from_returns_matrix
from .cpcv import CombinatorialPurgedCV
from .splits import is_oos_split, is_oos_split_by_date
from .report import consolidated_report, format_report

__all__ = [
    "evaluate_returns",
    "evaluate_equity",
    "returns_from_equity",
    "equity_from_returns",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "cagr",
    "max_drawdown",
    "drawdown_series",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "min_track_record_length",
    "expected_max_sharpe",
    "probability_of_backtest_overfitting",
    "pbo_from_returns_matrix",
    "CombinatorialPurgedCV",
    "is_oos_split",
    "is_oos_split_by_date",
    "consolidated_report",
    "format_report",
]
