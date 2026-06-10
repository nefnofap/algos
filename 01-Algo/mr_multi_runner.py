"""
Multi-asset mean-reversion v2.1 sweep runner.
Runs the classes from mean_reversion_v2_1.py on a ticker basket
and prints a consolidated results table.
"""
import sys, os, json

# Suppress matplotlib display
os.environ["MPLBACKEND"] = "Agg"

# Path to the v2.1 module
sys.path.insert(0, r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

# Import the v2.1 module directly
import importlib.util
spec = importlib.util.spec_from_file_location(
    "mr_v21", r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion\mean_reversion_v2_1.py"
)
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

TICKERS = [
    "ETH-USD",
    "BTC-USD",
    "SOL-USD",
    "AAPL",
    "MSFT",
    "SPY",
    "QQQ",
    "GC=F",
    "EURUSD=X",
    "GBPUSD=X",
]

out_dir = r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion\results_multi"
os.makedirs(out_dir, exist_ok=True)

rows = []
for ticker in TICKERS:
    print(f"\n{'='*60}\n  {ticker}\n{'='*60}")
    try:
        res = mr.run(ticker=ticker, start_date="2020-01-01", end_date="2024-12-31")
        if res is None:
            continue
        m = res["metrics"]
        rows.append({
            "ticker": ticker,
            "trades": m["total_trades"],
            "win_rate": m["win_rate_pct"],
            "total_return": m["total_return_pct"],
            "ann_return": m["annualised_return"],
            "sharpe": m["sharpe_ratio"],
            "max_dd": m["max_drawdown_pct"],
            "profit_factor": m["profit_factor"],
        })
    except Exception as e:
        print(f"  ERROR: {e}")
        rows.append({
            "ticker": ticker,
            "trades": None,
            "win_rate": None,
            "total_return": None,
            "ann_return": None,
            "sharpe": None,
            "max_dd": None,
            "profit_factor": None,
            "error": str(e),
        })

df = pd.DataFrame(rows)
csv_path = os.path.join(out_dir, "mr_multi_results.csv")
df.to_csv(csv_path, index=False)

print("\n" + "="*80)
print("  CONSOLIDATED MEAN REVERSION v2.1 — MULTI-ASSET RESULTS")
print("="*80)
print(df.to_string(index=False))
print(f"\nSaved to {csv_path}")
