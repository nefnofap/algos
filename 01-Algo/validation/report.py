"""
Consolidated validation report.

Pulls together the full metric suite plus PSR/DSR for one strategy's return
stream, optionally over an IS/OOS split, and renders a readable table. This is
the single entry point a strategy project calls to get "the full institutional
dashboard" all four conversations asked for.
"""

from __future__ import annotations

import json

from .metrics import evaluate_returns, sharpe_ratio
from .psr_dsr import (
    probabilistic_sharpe_ratio,
    deflated_sharpe_ratio,
    min_track_record_length,
)


def _augment(returns, periods_per_year, n_trials, sr_variance,
             trades_per_year):
    m = evaluate_returns(returns, periods_per_year, trades_per_year)
    m["psr"] = probabilistic_sharpe_ratio(returns, sr_benchmark=0.0)
    m["min_trl"] = min_track_record_length(returns, sr_benchmark=0.0,
                                           confidence=0.95)
    if n_trials and n_trials > 1 and sr_variance is not None:
        m["dsr"] = deflated_sharpe_ratio(returns, n_trials, sr_variance)
    else:
        m["dsr"] = None
    return m


def consolidated_report(
    returns,
    *,
    name: str = "strategy",
    periods_per_year: int = 252,
    is_returns=None,
    oos_returns=None,
    n_trials: int | None = None,
    sr_variance_across_trials: float | None = None,
    trades_per_year: float | None = None,
    pbo_result: dict | None = None,
) -> dict:
    """
    Build a report dict.

    Pass either `returns` (full stream) and/or an explicit (`is_returns`,
    `oos_returns`) pair. `n_trials` + `sr_variance_across_trials` enable the
    Deflated Sharpe Ratio. `pbo_result` (from validation.pbo) is attached if
    given.
    """
    report: dict = {"name": name, "periods_per_year": periods_per_year}

    if returns is not None:
        report["full"] = _augment(returns, periods_per_year, n_trials,
                                   sr_variance_across_trials, trades_per_year)
    if is_returns is not None:
        report["in_sample"] = _augment(is_returns, periods_per_year, n_trials,
                                       sr_variance_across_trials, trades_per_year)
    if oos_returns is not None:
        report["out_of_sample"] = _augment(oos_returns, periods_per_year,
                                            n_trials, sr_variance_across_trials,
                                            trades_per_year)
    if pbo_result is not None:
        report["pbo"] = {
            "pbo": pbo_result.get("pbo"),
            "n_partitions": pbo_result.get("n_partitions"),
            "median_oos_rank": pbo_result.get("median_oos_rank"),
            "n_configs": pbo_result.get("n_configs"),
        }
    return report


# Rows shown in the pretty table, in order: (key, label, format)
_ROWS = [
    ("n_periods",         "Periods",            "{:,.0f}"),
    ("total_return",      "Total return",       "{:+.2%}"),
    ("cagr",              "CAGR",               "{:+.2%}"),
    ("annual_volatility", "Annual vol",         "{:.2%}"),
    ("sharpe",            "Sharpe",             "{:+.3f}"),
    ("sortino",           "Sortino",            "{:+.3f}"),
    ("calmar",            "Calmar",             "{:+.3f}"),
    ("max_drawdown",      "Max drawdown",       "{:.2%}"),
    ("avg_drawdown",      "Avg drawdown",       "{:.2%}"),
    ("pain_index",        "Pain index",         "{:.2%}"),
    ("win_rate",          "Win rate",           "{:.2%}"),
    ("profit_factor",     "Profit factor",      "{:.3f}"),
    ("skew",              "Skew",               "{:+.3f}"),
    ("kurtosis",          "Excess kurtosis",    "{:+.3f}"),
    ("best_period",       "Best period",        "{:+.2%}"),
    ("worst_period",      "Worst period",       "{:+.2%}"),
    ("psr",               "PSR (>0)",           "{:.2%}"),
    ("dsr",               "Deflated Sharpe",    "{:.2%}"),
    ("min_trl",           "Min TRL (periods)",  "{:,.0f}"),
    ("trades_per_week",   "Trades / week",      "{:.2f}"),
]


def _fmt(val, spec):
    if val is None:
        return "—"
    try:
        if val != val:  # NaN
            return "—"
        if val in (float("inf"), float("-inf")):
            return "inf"
        return spec.format(val)
    except (ValueError, TypeError):
        return str(val)


def format_report(report: dict) -> str:
    """Render the report dict as a monospaced table string."""
    cols = [c for c in ("full", "in_sample", "out_of_sample") if c in report]
    if not cols:
        return f"(no metric blocks in report '{report.get('name')}')"
    headers = {"full": "Full", "in_sample": "In-sample",
               "out_of_sample": "Out-of-sample"}

    lines = []
    title = f"  Validation report: {report.get('name', 'strategy')}  "
    lines.append("=" * max(60, len(title)))
    lines.append(title)
    lines.append("=" * max(60, len(title)))

    label_w = max(len(lbl) for _, lbl, _ in _ROWS) + 1
    col_w = 16
    head = " " * label_w + "".join(f"{headers[c]:>{col_w}}" for c in cols)
    lines.append(head)
    lines.append("-" * len(head))

    for key, lbl, spec in _ROWS:
        if not any(key in report[c] for c in cols):
            continue
        row = f"{lbl:<{label_w}}"
        for c in cols:
            row += f"{_fmt(report[c].get(key), spec):>{col_w}}"
        lines.append(row)

    if "pbo" in report:
        p = report["pbo"]
        lines.append("-" * len(head))
        pbo_v = p.get("pbo")
        verdict = ""
        if pbo_v is not None:
            verdict = "  (HIGH — likely overfit)" if pbo_v > 0.5 else "  (acceptable)"
            lines.append(f"PBO (CSCV): {pbo_v:.1%} over "
                         f"{p.get('n_partitions')} partitions, "
                         f"{p.get('n_configs')} configs{verdict}")
            lines.append(f"Median OOS rank of IS-best: "
                         f"{p.get('median_oos_rank')}/{p.get('n_configs')}")
    lines.append("=" * len(head))
    return "\n".join(lines)


def to_json(report: dict, indent: int = 2) -> str:
    return json.dumps(report, indent=indent, default=str)
