"""Generate ~2000 bars of synthetic trending+ranging OHLCV and run the engine.

Standalone: no network or yfinance required. Fixed seed for reproducibility.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithm.main_algo import InstitutionalTrendAlgo
from backtest.engine import BacktestEngine
from backtest.synthetic_data import generate_synthetic_ohlcv

SEED = 42
N_BARS = 2000


def main() -> None:
    print(f"Generating {N_BARS} synthetic OHLCV bars (seed={SEED})...")
    df = generate_synthetic_ohlcv(n_bars=N_BARS, seed=SEED)
    print(f"Price range: {df['close'].min():.2f} -> {df['close'].max():.2f}")
    print(f"Bars: {len(df)} | {df.index[0]} .. {df.index[-1]}")

    algo = InstitutionalTrendAlgo()
    engine = BacktestEngine(algo)
    metrics = engine.run(df)

    rows = [
        ("Total trades", f"{metrics['total_trades']}"),
        ("Win rate", f"{metrics['win_rate'] * 100:.2f}%"),
        ("Total return", f"{metrics['total_return_pct']:.2f}%"),
        ("Total PnL", f"{metrics['total_pnl']:.2f}"),
        ("Avg PnL/trade", f"{metrics['avg_pnl']:.2f}"),
        ("Profit factor", f"{metrics['profit_factor']:.3f}"),
        ("Max drawdown", f"{metrics['max_drawdown']:.2f}%"),
        ("Sharpe (x252^.5)", f"{metrics['sharpe']:.3f}"),
        ("Initial balance", f"{metrics['initial_balance']:.2f}"),
        ("Final balance", f"{metrics['final_balance']:.2f}"),
    ]

    width = max(len(k) for k, _ in rows)
    print("\n+" + "-" * (width + 24) + "+")
    print(f"| {'SYNTHETIC BACKTEST METRICS':<{width + 22}} |")
    print("+" + "-" * (width + 24) + "+")
    for k, v in rows:
        print(f"| {k:<{width}} : {v:>18} |")
    print("+" + "-" * (width + 24) + "+\n")


if __name__ == "__main__":
    main()
