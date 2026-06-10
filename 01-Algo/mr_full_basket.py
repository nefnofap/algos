"""
Mean Reversion v2.1 — Full multi-asset basket runner.
Covers metals, indices, crypto, commodities, FX.
"""
import sys, os
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import importlib.util
spec = importlib.util.spec_from_file_location(
    "mr_v21", r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion\mean_reversion_v2_1.py"
)
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

BASKET = {
    "Metals":       ["GC=F", "SI=F", "HG=F", "PALL=F"],
    "Indices":      ["ES=F", "NQ=F", "YM=F", "SPY", "QQQ", "IWM", "DIA"],
    "Crypto":       ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"],
    "Commodities":  ["CL=F", "NG=F", "ZC=F", "ZW=F", "SB=F"],
    "FX":           ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X"],
}

out_dir = r"C:\Users\Jash\Documents\Algo\01-Algo\Mean_reversion\results_full_basket"
os.makedirs(out_dir, exist_ok=True)

all_rows = []
for asset_class, tickers in BASKET.items():
    for ticker in tickers:
        print(f"\n{'='*60}\n  [{asset_class}] {ticker}\n{'='*60}")
        try:
            res = mr.run(ticker=ticker, start_date="2020-01-01", end_date="2024-12-31")
            if res is None:
                all_rows.append({
                    "asset_class": asset_class, "ticker": ticker,
                    "trades": 0, "win_rate": np.nan, "total_return": np.nan,
                    "sharpe": np.nan, "max_dd": np.nan, "profit_factor": np.nan,
                    "status": "no_data"
                })
                continue
            m = res["metrics"]
            all_rows.append({
                "asset_class": asset_class, "ticker": ticker,
                "trades":      int(m["total_trades"]),
                "win_rate":    m["win_rate_pct"],
                "total_return":m["total_return_pct"],
                "ann_return":  m["annualised_return"],
                "sharpe":      m["sharpe_ratio"],
                "max_dd":      m["max_drawdown_pct"],
                "profit_factor":m["profit_factor"],
                "status":      "OK"
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            all_rows.append({
                "asset_class": asset_class, "ticker": ticker,
                "trades": 0, "win_rate": np.nan, "total_return": np.nan,
                "sharpe": np.nan, "max_dd": np.nan, "profit_factor": np.nan,
                "status": str(e)[:50]
            })

df = pd.DataFrame(all_rows)
csv_path = os.path.join(out_dir, "mr_full_basket.csv")
df.to_csv(csv_path, index=False)

# Print grouped summary
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n" + "="*100)
print("  MEAN REVERSION v2.1 — FULL BASKET SUMMARY")
print("="*100)
for cls in BASKET:
    sub = df[df["asset_class"] == cls].copy()
    sub["_sort"] = sub["sharpe"].fillna(-99)
    sub = sub.sort_values("_sort", ascending=False).drop("_sort", axis=1)
    print(f"\n--- {cls} ---")
    print(sub[["ticker","trades","win_rate","total_return","sharpe","max_dd","profit_factor"]].to_string(index=False))

print(f"\n\nSaved to {csv_path}")
