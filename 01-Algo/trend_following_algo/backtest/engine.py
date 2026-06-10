"""Backtest engine for the SMO trend-following algorithm.

Bug fix #6: each closed trade stores its realized ``pnl`` (the v1 spec read
``t["pnl"]`` in metrics but never wrote it). PnL is computed on exit using
direction, entry/exit price, position size, and the contract multiplier.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from algorithm.main_algo import InstitutionalTrendAlgo


class BacktestEngine:
    """Walk bars and drive an InstitutionalTrendAlgo, recording trades/equity."""

    def __init__(
        self,
        algo: Optional[InstitutionalTrendAlgo] = None,
        contract_multiplier: float = 1.0,
        **algo_kwargs: Any,
    ) -> None:
        self.algo = algo if algo is not None else InstitutionalTrendAlgo(**algo_kwargs)
        self.contract_multiplier = contract_multiplier
        self.signals: List[Any] = []
        self.equity_curve: List[float] = []
        self.trades: List[Dict[str, Any]] = []
        self._open_trade: Optional[Dict[str, Any]] = None

    def _close_trade(self, exit_price: float, exit_ts: Any, reason: str) -> None:
        """Close the open trade and compute its pnl (Fix #6)."""
        t = self._open_trade
        if t is None:
            return
        direction = t["direction"]
        entry = t["entry_price"]
        size = t["position_size"]
        if direction == "long":
            pnl = (exit_price - entry) * size * self.contract_multiplier
        else:
            pnl = (entry - exit_price) * size * self.contract_multiplier
        t["exit_price"] = exit_price
        t["exit_timestamp"] = exit_ts
        t["exit_reason"] = reason
        t["pnl"] = float(pnl)  # Fix #6: write pnl per closed trade.
        self.algo.account_balance += pnl
        self.trades.append(t)
        self._open_trade = None

    def run(self, df: pd.DataFrame, tick_provider=None) -> Dict[str, Any]:
        """Run the backtest across ``df`` from hull_period to the end.

        ``tick_provider`` is an optional callable(i) -> list-of-ticks for bar i;
        when None, the algo uses the synthetic order-flow proxy.
        """
        start = self.algo.hull_period
        n = len(df)
        for i in range(start, n):
            window = df.iloc[: i + 1]
            ticks = tick_provider(i) if tick_provider is not None else None
            signal = self.algo.run_bar(window, ticks)
            self.signals.append(signal)

            price = float(df["close"].iloc[i])
            ts = df.index[i]

            if signal.action == "ENTER":
                self._open_trade = {
                    "direction": signal.direction,
                    "entry_price": signal.entry_price,
                    "entry_timestamp": ts,
                    "stop_loss": signal.stop_loss,
                    "take_profit": signal.take_profit,
                    "position_size": signal.position_size,
                    "confidence": signal.confidence,
                }
            elif signal.action == "EXIT" and self._open_trade is not None:
                exit_price = signal.exit_price if signal.exit_price is not None else price
                self._close_trade(exit_price, ts, signal.rationale)

            # Mark-to-market equity.
            equity = self.algo.account_balance
            if self._open_trade is not None:
                t = self._open_trade
                if t["direction"] == "long":
                    unreal = (price - t["entry_price"]) * t["position_size"] * self.contract_multiplier
                else:
                    unreal = (t["entry_price"] - price) * t["position_size"] * self.contract_multiplier
                equity += unreal
            self.equity_curve.append(equity)

        # Close any dangling position at the last price.
        if self._open_trade is not None:
            self._close_trade(float(df["close"].iloc[-1]), df.index[-1], "end of data")

        return self.calculate_metrics()

    def calculate_metrics(self) -> Dict[str, Any]:
        """Compute performance metrics over the recorded trades/equity."""
        trades = self.trades
        starting_balance = self.equity_curve[0] if self.equity_curve else self.algo.account_balance
        # Reconstruct starting balance from final balance minus realized pnl.
        total_pnl = sum(t["pnl"] for t in trades)
        final_balance = self.algo.account_balance
        initial_balance = final_balance - total_pnl

        total_trades = len(trades)
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] < 0]
        win_rate = (len(wins) / total_trades) if total_trades else 0.0
        avg_pnl = (total_pnl / total_trades) if total_trades else 0.0

        gross_profit = sum(t["pnl"] for t in wins)
        gross_loss = abs(sum(t["pnl"] for t in losses))
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        else:
            profit_factor = float("inf") if gross_profit > 0 else 0.0

        total_return_pct = (total_pnl / initial_balance * 100.0) if initial_balance else 0.0

        # Max drawdown from the equity curve.
        max_drawdown = 0.0
        if self.equity_curve:
            eq = np.asarray(self.equity_curve, dtype=float)
            running_max = np.maximum.accumulate(eq)
            drawdowns = (running_max - eq) / np.where(running_max == 0, 1, running_max)
            max_drawdown = float(np.max(drawdowns)) * 100.0

        # Sharpe from per-trade returns (mean/std * sqrt(252)).
        sharpe = 0.0
        if total_trades > 1:
            pnls = np.array([t["pnl"] for t in trades], dtype=float)
            returns = pnls / initial_balance if initial_balance else pnls
            std = returns.std(ddof=1)
            if std > 0:
                sharpe = float(returns.mean() / std * np.sqrt(252))

        return {
            "total_return_pct": total_return_pct,
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "max_drawdown": max_drawdown,
            "sharpe": sharpe,
            "total_trades": total_trades,
            "profit_factor": profit_factor,
            "total_pnl": total_pnl,
            "initial_balance": initial_balance,
            "final_balance": final_balance,
        }
