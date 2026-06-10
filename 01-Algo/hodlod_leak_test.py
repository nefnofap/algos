import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "orb_strategy"))
sys.path.insert(0, str(ROOT / "hod_lod_algorithm" / "src"))

from backtest.data_loader import iter_bars
from institutional_hod_lod.algorithm import InstitutionalHODLODAlgorithm, safe_generate_signal
from institutional_hod_lod.microstructure import bulk_volume_classification

DATA = ROOT / "summarized results" / "data" / "BTCUSD_5m.csv"
bars = list(iter_bars(DATA))
print(f"loaded {len(bars)} BTC bars  {bars[0].ts} -> {bars[-1].ts}")

prices = np.array([b.c for b in bars], float)
vols = np.array([b.v for b in bars], float)
bidv, askv = bulk_volume_classification(prices, vols)  # global-std (leak #1), kept to match orig
algo = InstitutionalHODLODAlgorithm(lookback_period=50, value_area_pct=0.70)

RISK = 0.0015
step = 12


def simulate(entry, stop, tgt, long, start, n):
    risk = abs(entry - stop)
    if risk <= 0:
        return None, -1
    last_j = -1
    for j in range(start + 1, min(n, start + 288)):
        hi, lo = bars[j].h, bars[j].l
        if long:
            if lo <= stop:
                return -1.0, j
            if hi >= tgt:
                return (tgt - entry) / risk, j
        else:
            if hi >= stop:
                return -1.0, j
            if lo <= tgt:
                return (entry - tgt) / risk, j
        last_j = j
    return None, last_j


def run(mode):
    i = 60
    n = len(bars)
    open_until = -1
    rets = []
    stale = []
    while i < n:
        if i <= open_until:
            i += 1
            continue
        win_p = prices[max(0, i - 300):i + 1]
        res = safe_generate_signal(
            algo, win_p, bidv[max(0, i - 300):i + 1], askv[max(0, i - 300):i + 1],
            np.arange(1, len(win_p) + 1, dtype=float))
        sig = res.get("hod_signal") or res.get("lod_signal")
        if sig and not res.get("error"):
            entry, stop, tgt = sig["entry_price"], sig["stop_loss"], sig["take_profit"]
            long = sig["direction"] == "long"
            price_now = bars[i].c
            gap = (price_now - entry) / price_now if long else (entry - price_now) / price_now
            stale.append(gap)
            if mode == "exec":
                if i + 1 >= n:
                    break
                exec_entry = bars[i + 1].o
                risk_dist = abs(entry - stop)
                if long:
                    stop = exec_entry - risk_dist
                    tgt = exec_entry + 2 * risk_dist
                else:
                    stop = exec_entry + risk_dist
                    tgt = exec_entry - 2 * risk_dist
                entry = exec_entry
                start = i + 1
            else:
                start = i
            r, lastj = simulate(entry, stop, tgt, long, start, n)
            if lastj > 0:
                open_until = lastj
            if r is not None:
                rets.append(r * RISK)
        i += step
    return np.array(rets), np.array(stale)


def stats(r):
    if len(r) == 0:
        return "no trades"
    wins = (r > 0).sum()
    gross_w = r[r > 0].sum()
    gross_l = -r[r < 0].sum()
    pf = gross_w / gross_l if gross_l > 0 else float("inf")
    sh = r.mean() / r.std() if r.std() > 0 else 0.0
    return (f"trades={len(r):4d}  win={wins/len(r):.3f}  pf={pf:.2f}  "
            f"per-trade-sharpe={sh:+.3f}  total_ret={r.sum():+.4f}")


orig, stale = run("orig")
exec_, _ = run("exec")

print()
print("stale-entry gap (signed so + = favorable lookahead, as fraction of price):")
print(f"  mean={stale.mean():+.5f}  median={np.median(stale):+.5f}  "
      f"%favorable={(stale > 0).mean():.3f}  (n={len(stale)})")
print()
print("ORIGINAL (stale entry, as benchmarked):")
print("  " + stats(orig))
print()
print("EXECUTABLE (fill at next-bar open, same risk dist + 2R):")
print("  " + stats(exec_))
