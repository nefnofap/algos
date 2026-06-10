"""Uniform result contract + comparison table for the cross-strategy backtests.

Every strategy adapter reduces its run to a list of **per-trade fractional
returns on initial capital** (e.g. +0.012 = a trade that made +1.2% of starting
equity) and, where the engine exposes it, a list of **R-multiples**. From those
two streams this module computes one consistent metric set so the six strategies
sit in a single comparable table.

Metrics reuse ``validation/metrics.py`` (the project's vetted, numpy-only suite).
Sharpe is annualized from per-trade returns using the trade frequency implied by
the test window, so it is comparable across strategies that trade at different
rates. This differs from each repo's own Sharpe convention by design.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from validation import metrics as M


@dataclass
class StrategyResult:
    name: str
    tf: str
    window: str
    n_trades: int
    win_rate: float        # fraction 0..1
    avg_r: float           # mean R-multiple (nan if engine gives no R)
    profit_factor: float
    return_pct: float      # total return on initial capital, %
    max_dd_pct: float      # max drawdown, % (positive number)
    sharpe: float          # annualized, per-trade basis
    note: str = ""


def summarize_trades(
    name: str,
    tf: str,
    window: str,
    returns: Sequence[float],
    *,
    risk_pct: Optional[float] = None,
    years: Optional[float] = None,
    native_return_pct: Optional[float] = None,
    native_max_dd_pct: Optional[float] = None,
    note: str = "",
) -> StrategyResult:
    """Build a StrategyResult from per-trade fractional returns.

    ``returns``   per-trade P&L as a fraction of *initial* capital.
    ``risk_pct``  the strategy's risk per trade; ``avg_r`` is computed as
                  ``mean(returns) / risk_pct`` (expectancy in units of that
                  strategy's own R). Derived centrally rather than trusting each
                  engine's R field, which are not all realized-R.
    ``years``     calendar span of the test, used to annualize Sharpe.
    ``native_return_pct`` / ``native_max_dd_pct`` override the reconstructed
                  return/drawdown with the engine's own figures. Use for engines
                  with partial exits or variable sizing (ORB, trend, pullback),
                  where ``compound(risk_pct × R)`` would misstate the curve.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)

    if n == 0:
        return StrategyResult(name, tf, window, 0, float("nan"), float("nan"),
                              float("nan"), 0.0, 0.0, 0.0,
                              note=(note + " (no trades)").strip())

    win = float(np.mean(r > 0.0))
    pf = M.profit_factor(r)

    # Total return: compound per-trade returns, unless the engine supplied its
    # own (correct for partial-exit / variable-sizing engines).
    total_ret = float(np.prod(1.0 + r) - 1.0) * 100.0
    if native_return_pct is not None:
        total_ret = float(native_return_pct)

    # Max drawdown from the compounded per-trade equity curve (or native).
    max_dd = abs(M.max_drawdown(r)) * 100.0
    if native_max_dd_pct is not None:
        max_dd = abs(float(native_max_dd_pct))

    # Annualized Sharpe on a per-trade basis. trades/year sets periods_per_year.
    if years and years > 0:
        ppy = max(1.0, n / years)
    else:
        ppy = float(n)
    sharpe = M.sharpe_ratio(r, periods_per_year=int(round(ppy)))

    if risk_pct and risk_pct > 0:
        avg_r = float(r.mean() / risk_pct)
    else:
        avg_r = float("nan")

    return StrategyResult(
        name=name, tf=tf, window=window, n_trades=n,
        win_rate=win, avg_r=avg_r, profit_factor=float(pf),
        return_pct=total_ret, max_dd_pct=max_dd, sharpe=float(sharpe),
        note=note,
    )


def _fmt(x: float, spec: str, dash: str = "  -  ") -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return dash
    return format(x, spec)


def print_table(results: Sequence[StrategyResult]) -> str:
    """Render the comparison table to a string and print it."""
    cols = ["strategy", "tf", "window", "trades", "win%", "avgR",
            "PF", "return%", "maxDD%", "Sharpe", "note"]
    rows = []
    for s in results:
        rows.append([
            s.name, s.tf, s.window, str(s.n_trades),
            _fmt(s.win_rate * 100 if s.win_rate == s.win_rate else float("nan"), ".1f"),
            _fmt(s.avg_r, "+.2f"),
            _fmt(s.profit_factor, ".2f"),
            _fmt(s.return_pct, "+.1f"),
            _fmt(s.max_dd_pct, ".1f"),
            _fmt(s.sharpe, "+.2f"),
            s.note or "",
        ])
    widths = [max(len(str(c)), max((len(r[i]) for r in rows), default=0))
              for i, c in enumerate(cols)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*cols), "-" * (sum(widths) + 2 * (len(cols) - 1))]
    lines += [fmt.format(*r) for r in rows]
    table = "\n".join(lines)
    print(table)
    return table


def write_json(results: Sequence[StrategyResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump([asdict(s) for s in results], f, indent=2)
