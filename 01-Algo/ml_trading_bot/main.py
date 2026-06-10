"""CLI entry point for the ML trading bot.

Runs the end-to-end training pipeline then a backtest on the held-out slice,
printing the metrics and trades-per-week.

Examples
--------
    python main.py --synthetic --fast --n-trials 5
    python main.py --ticker AAPL --forward-days 5 --n-trials 50
"""
from __future__ import annotations

import argparse
import sys

# Support running both as `python main.py` and `python -m ml_trading_bot.main`.
if __package__ in (None, ""):
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ml_trading_bot.config.training_config import TrainingConfig
    from ml_trading_bot.train.train_module import run_pipeline
    from ml_trading_bot.backtest.backtester import run_backtest
else:  # pragma: no cover
    from .config.training_config import TrainingConfig
    from .train.train_module import run_pipeline
    from .backtest.backtester import run_backtest


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LightGBM next-week direction trading bot (educational).")
    p.add_argument("--ticker", default="SPY", help="Instrument symbol (default: SPY)")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic OHLCV instead of yfinance")
    p.add_argument("--n-trials", type=int, default=20, help="Optuna trials (default: 20)")
    p.add_argument("--forward-days", type=int, default=5, help="Prediction horizon in trading days (default: 5)")
    p.add_argument("--period", default="5y", help="History period for yfinance/synthetic (default: 5y)")
    p.add_argument("--fast", action="store_true", help="Fast mode: fewer features/trials/repeats")
    return p.parse_args(argv)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4f}"
    return str(v)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = TrainingConfig(
        ticker=args.ticker,
        synthetic=args.synthetic,
        n_trials=args.n_trials,
        forward_days=args.forward_days,
        period=args.period,
        fast=args.fast,
    )

    print(f"=== Training {cfg.ticker} (synthetic={cfg.synthetic}, fast={cfg.fast}, "
          f"n_trials={cfg.n_trials}, forward_days={cfg.forward_days}) ===")
    pr = run_pipeline(cfg)

    print(f"\nSelected features ({len(pr.selected_features)}): {pr.selected_features}")
    print(f"Best validation threshold: {pr.best_threshold}")
    print("\n--- Model scores ---")
    for k in ("accuracy", "f1", "roc_auc", "best_f1_validation"):
        if k in pr.scores:
            print(f"  {k:20s}: {_fmt(pr.scores[k])}")

    # Backtest on the held-out test slice using the selected threshold.
    res = pr.train_result
    X_test_s = res.scaler.transform(res.X_test)
    proba = res.model.predict_proba(X_test_s)[:, 1]
    prices = pr.clean_df.loc[res.X_test.index, "Close"]
    bt = run_backtest(prices, proba, threshold=pr.best_threshold,
                      cost_bps=cfg.transaction_cost_bps)

    print("\n--- Backtest metrics (held-out slice) ---")
    for k, v in bt.metrics.items():
        print(f"  {k:20s}: {_fmt(v)}")

    print("\n--- Buy & hold (same slice) ---")
    for k in ("total_return", "cagr", "sharpe", "max_drawdown"):
        print(f"  {k:20s}: {_fmt(bt.buy_hold_metrics[k])}")

    print(f"\nTrades per week: {_fmt(bt.metrics['trades_per_week'])}")
    print(f"\nArtifacts saved under: {cfg.artifacts_dir}")
    print("NOTE: educational pipeline only — technical-only daily-direction edge is ~nil. "
          "Not investment advice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
