"""CLI entry point for the SMO trend-following backtest.

Usage:
    python main.py                 # 2000 synthetic bars, seed 42
    python main.py --bars 1500 --seed 7
    python main.py --csv data.csv  # load OHLCV from CSV

The synthetic backtest is fully standalone (no network / yfinance required).
yfinance is only used as an optional data source when --symbol is given.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from algorithm.main_algo import InstitutionalTrendAlgo
from backtest.engine import BacktestEngine
from backtest.synthetic_data import generate_synthetic_ohlcv


def load_csv(path: str) -> pd.DataFrame:
    """Load an OHLCV CSV with columns open, high, low, close, volume."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    rename = {}
    for need in ("open", "high", "low", "close", "volume"):
        if need in cols:
            rename[cols[need]] = need
    df = df.rename(columns=rename)
    # Try to set a datetime index.
    for tcol in ("timestamp", "date", "datetime", "time"):
        if tcol in cols:
            df.index = pd.to_datetime(df[cols[tcol]])
            break
    return df[["open", "high", "low", "close", "volume"]]


def maybe_load_yfinance(symbol: str, period: str, interval: str):
    """Optional yfinance loader. Returns None if unavailable/offline."""
    try:
        import yfinance as yf  # noqa: WPS433
    except Exception:
        print("yfinance not installed; falling back to synthetic data.")
        return None
    try:
        data = yf.download(symbol, period=period, interval=interval, progress=False)
        if data is None or data.empty:
            return None
        data.columns = [str(c).lower() for c in data.columns]
        return data[["open", "high", "low", "close", "volume"]]
    except Exception as exc:  # pragma: no cover - network path
        print(f"yfinance download failed ({exc}); using synthetic data.")
        return None


def print_metrics(metrics: dict) -> None:
    print("\n==================== BACKTEST METRICS ====================")
    print(f"  Total trades     : {metrics['total_trades']}")
    print(f"  Win rate         : {metrics['win_rate'] * 100:.2f}%")
    print(f"  Total return     : {metrics['total_return_pct']:.2f}%")
    print(f"  Total PnL        : {metrics['total_pnl']:.2f}")
    print(f"  Avg PnL/trade    : {metrics['avg_pnl']:.2f}")
    print(f"  Profit factor    : {metrics['profit_factor']:.3f}")
    print(f"  Max drawdown     : {metrics['max_drawdown']:.2f}%")
    print(f"  Sharpe (x252^.5) : {metrics['sharpe']:.3f}")
    print(f"  Initial balance  : {metrics['initial_balance']:.2f}")
    print(f"  Final balance    : {metrics['final_balance']:.2f}")
    print("==========================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="SMO trend-following backtest.")
    parser.add_argument("--csv", type=str, default=None, help="Optional OHLCV CSV path.")
    parser.add_argument("--bars", type=int, default=2000, help="Synthetic bars (default 2000).")
    parser.add_argument("--seed", type=int, default=42, help="Synthetic RNG seed.")
    parser.add_argument("--symbol", type=str, default=None, help="Optional yfinance symbol.")
    parser.add_argument("--period", type=str, default="60d", help="yfinance period.")
    parser.add_argument("--interval", type=str, default="1h", help="yfinance interval.")
    parser.add_argument("--balance", type=float, default=10000.0, help="Account balance.")
    args = parser.parse_args()

    if args.csv:
        print(f"Loading data from CSV: {args.csv}")
        df = load_csv(args.csv)
    elif args.symbol:
        df = maybe_load_yfinance(args.symbol, args.period, args.interval)
        if df is None:
            print(f"Generating {args.bars} synthetic bars (seed={args.seed}).")
            df = generate_synthetic_ohlcv(n_bars=args.bars, seed=args.seed)
    else:
        print(f"Generating {args.bars} synthetic bars (seed={args.seed}).")
        df = generate_synthetic_ohlcv(n_bars=args.bars, seed=args.seed)

    print(f"Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    algo = InstitutionalTrendAlgo(account_balance=args.balance)
    engine = BacktestEngine(algo)
    metrics = engine.run(df)
    print_metrics(metrics)


if __name__ == "__main__":
    main()
