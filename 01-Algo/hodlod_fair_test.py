"""
Fair HODLOD test harness.

Purpose: measure whether the HOD/LOD reversal SIGNAL carries any real forward
edge once (a) the fill is executable (next-bar open, not the stale absorption
candle), and (b) order-flow quality can be swapped in.

Two questions, separated:
  Q1 (structure): with an honest fill, does the strategy's 2R trade make money?
  Q2 (signal):    independent of the 2R structure, does a HODLOD long/short
                  signal predict forward return at all? (mean k-bar forward
                  return, sign-aligned to the signal direction, vs the
                  unconditional baseline.) This is the number that real L2
                  order-flow would have to move.

ORDER-FLOW INJECTION
--------------------
`bidv, askv` default to Bulk Volume Classification (synthetic, std_window=200 so
there is NO global-std lookahead). When Bitunix L2 history is available, pass
real per-bar bid/ask traded volume into run_fair(...) to answer Q1/Q2 for real
order-flow. Everything else stays identical, so any change in the numbers is
attributable to order-flow quality alone.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "orb_strategy"))
sys.path.insert(0, str(ROOT / "hod_lod_algorithm" / "src"))

from backtest.data_loader import iter_bars
from institutional_hod_lod.algorithm import InstitutionalHODLODAlgorithm, safe_generate_signal
from institutional_hod_lod.microstructure import bulk_volume_classification

RISK = 0.0015
STEP = 12
FWD = 24  # forward-edge horizon in bars (~2h on 5m)


def load(symbol_csv):
    bars = list(iter_bars(ROOT / "summarized results" / "data" / symbol_csv))
    p = np.array([b.c for b in bars], float)
    v = np.array([b.v for b in bars], float)
    return bars, p, v


def run_fair(bars, prices, bidv=None, askv=None, label="BVC(window=200)"):
    """Executable-fill backtest + raw forward-edge diagnostic.

    bidv/askv: pass real L2 bid/ask traded volume to test real order-flow.
    Defaults to rolling-window BVC (no global-std leak)."""
    n = len(bars)
    if bidv is None or askv is None:
        vols = np.array([b.v for b in bars], float)
        bidv, askv = bulk_volume_classification(prices, vols, std_window=200)

    algo = InstitutionalHODLODAlgorithm(lookback_period=50, value_area_pct=0.70)
    rets = []          # Q1: executable 2R trade returns
    fwd_aligned = []   # Q2: sign-aligned k-bar forward return after each signal
    i = 60
    open_until = -1
    while i < n - FWD:
        if i <= open_until:
            i += 1
            continue
        wp = prices[max(0, i - 300):i + 1]
        res = safe_generate_signal(
            algo, wp, bidv[max(0, i - 300):i + 1], askv[max(0, i - 300):i + 1],
            np.arange(1, len(wp) + 1, dtype=float))
        sig = res.get("hod_signal") or res.get("lod_signal")
        if sig and not res.get("error"):
            long = sig["direction"] == "long"
            # Q2: raw forward edge, fill at next-bar open, no stop/target
            ee = bars[i + 1].o
            fwd = (prices[i + 1 + FWD] - ee) / ee
            fwd_aligned.append(fwd if long else -fwd)
            # Q1: executable 2R trade, risk distance preserved from the signal
            rd = abs(sig["entry_price"] - sig["stop_loss"])
            if rd > 0:
                stop = ee - rd if long else ee + rd
                tgt = ee + 2 * rd if long else ee - 2 * rd
                r = None
                for j in range(i + 2, min(n, i + 2 + 288)):
                    hi, lo = bars[j].h, bars[j].l
                    if long:
                        if lo <= stop:
                            r = -1.0; break
                        if hi >= tgt:
                            r = 2.0; break
                    else:
                        if hi >= stop:
                            r = -1.0; break
                        if lo <= tgt:
                            r = 2.0; break
                    open_until = j
                if r is not None:
                    rets.append(r * RISK)
        i += STEP
    return np.array(rets), np.array(fwd_aligned), label


def report(rets, fwd, label, baseline_fwd):
    print(f"\n--- order-flow source: {label} ---")
    if len(rets):
        w = (rets > 0).mean()
        gw = rets[rets > 0].sum(); gl = -rets[rets < 0].sum()
        pf = gw / gl if gl > 0 else float("inf")
        print(f"Q1 executable 2R trade: n={len(rets)}  win={w:.3f}  pf={pf:.2f}  total_ret={rets.sum():+.4f}")
    else:
        print("Q1 executable 2R trade: no trades")
    if len(fwd):
        # t-stat of sign-aligned forward return vs zero
        t = fwd.mean() / (fwd.std() / np.sqrt(len(fwd))) if fwd.std() > 0 else 0.0
        print(f"Q2 signal forward-edge ({FWD} bars): n={len(fwd)}  "
              f"mean_aligned={fwd.mean():+.5f}  t={t:+.2f}  "
              f"(unconditional |move| baseline={baseline_fwd:+.5f})")
        print("    edge exists only if mean_aligned > 0 with |t| >~ 2 AND beats baseline.")


if __name__ == "__main__":
    bars, p, v = load("BTCUSD_5m.csv")
    # unconditional baseline: mean absolute FWD-bar move, for scale reference
    base = np.mean(np.abs((p[FWD:] - p[:-FWD]) / p[:-FWD]))
    print(f"BTCUSD {len(bars)} bars {bars[0].ts} -> {bars[-1].ts}  FWD={FWD} bars")
    rets, fwd, label = run_fair(bars, p)          # synthetic order flow (BVC, no leak)
    report(rets, fwd, label, base)
    print("\nTo test REAL order-flow: call run_fair(bars, p, bidv=<L2 bid vol>, askv=<L2 ask vol>).")
