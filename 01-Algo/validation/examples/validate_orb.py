"""
End-to-end validation of the ORB strategy on REAL XAU 5m data using the shared
validation harness.

This is the integration the four conversations all asked for and none finished:
  * full risk-metrics suite (Sharpe/Sortino/Calmar/CAGR/DD/skew/kurtosis/...)
  * PSR + DSR (deflated for the number of presets tried)
  * PBO via CSCV across the preset family
  * a 2020-2023 in-sample / 2024-2025 out-of-sample split

Usage:
    python validation/examples/validate_orb.py --data path/to/XAU_5m_data.csv
    # data defaults to nefnofap/historicaldata's XAU_5m_data.csv if you cloned it.

It imports the ORB backtester directly (no network) and the validation package.
Per-trade R-multiples are used as the return stream (so periods_per_year is the
trade frequency, estimated from the trade timestamps).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# --- make both the validation package and the ORB backtester importable ---
ALGO_ROOT = Path(__file__).resolve().parents[2]      # .../01-Algo
sys.path.insert(0, str(ALGO_ROOT))
sys.path.insert(0, str(ALGO_ROOT / "orb_strategy"))

from validation import (                                    # noqa: E402
    consolidated_report, format_report, is_oos_split_by_date,
    pbo_from_returns_matrix,
)
from backtest.data_loader import iter_bars                  # noqa: E402
from backtest.run_backtest import PRESETS, build_config, INSTRUMENT_DEFAULTS  # noqa: E402
from backtest.strategy import Backtester                    # noqa: E402


class _Args:
    """Minimal args object accepted by build_config."""
    def __init__(self, preset: str):
        self.preset = preset
        self.row_size = 0.0
        self.sl_pad = 0.0
        self.or_start = "1630"
        self.or_end = "1645"
        self.session_end = "2300"
        self.va_pct = 70.0
        self.rr_breakout = self.rr_fakeout = self.rr_vwap = None
        self.be = True
        self.risk_pct = 1.0
        self.equity = 100_000.0
        self.slippage = 0.0
        self.use_breakout = self.use_fakeout = self.use_vwap = None
        self.mom_block_period = self.mom_block_pct = None
        self.adx_min = self.adx_max = None


def _parse_hhmm(s):
    from datetime import time
    s = s.replace(":", "")
    return time(int(s[:2]), int(s[2:]))


def run_preset(bars, preset: str):
    """Run one preset, return list of (exit_ts, r_multiple) for closed trades."""
    args = _Args(preset)
    cfg = build_config("XAU", args)
    cfg.or_start = _parse_hhmm(args.or_start)
    cfg.or_end = _parse_hhmm(args.or_end)
    cfg.session_end = _parse_hhmm(args.session_end)
    bt = Backtester(cfg)
    bt.run(bars)
    out = []
    for t in bt.trades:
        ts = t.exit_ts or t.entry_ts
        out.append((ts, float(t.r_multiple)))
    return out


# R-multiples are converted to fractional ACCOUNT returns at this per-trade risk
# so that compounding-based metrics (total return, drawdown, CAGR, Calmar) are
# meaningful. Scale-invariant metrics (Sharpe/Sortino/PSR/DSR/PBO) are unaffected.
RISK_PER_TRADE = 0.01   # 1% — matches the ORB backtest assumption


def r_to_account_return(r_multiple: float) -> float:
    return r_multiple * RISK_PER_TRADE


def trades_per_year(trade_ts) -> float:
    if len(trade_ts) < 2:
        return 52.0
    span_days = (max(trade_ts) - min(trade_ts)).days or 1
    return len(trade_ts) * 365.0 / span_days


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate ORB on real XAU data")
    default_data = ALGO_ROOT.parent / "Downloads" / "XAU_5m_data.csv"
    ap.add_argument("--data", default=str(default_data),
                    help="Path to XAU_5m_data.csv (semicolon-delimited)")
    ap.add_argument("--presets", nargs="*",
                    default=["v1", "v2c", "v2g", "v2t"],
                    help="Preset family to evaluate (also the DSR trial count)")
    ap.add_argument("--boundary", default="2024-01-01",
                    help="IS/OOS boundary date (ISO)")
    ap.add_argument("--champion", default="v2t",
                    help="Preset to produce the full IS/OOS report for")
    args = ap.parse_args(argv)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Data file not found: {data_path}\n"
              f"Clone https://github.com/nefnofap/historicaldata and pass "
              f"--data path/to/XAU_5m_data.csv", file=sys.stderr)
        return 2

    print(f"Loading {data_path} ...")
    bars = list(iter_bars(data_path))
    print(f"  {len(bars):,} bars  ({bars[0].ts.date()} -> {bars[-1].ts.date()})")

    # Run every preset; collect per-trade R series.
    results = {}
    for p in args.presets:
        if p not in PRESETS:
            print(f"  (skipping unknown preset {p})")
            continue
        trades = run_preset(bars, p)
        results[p] = trades
        print(f"  preset {p:4s}: {len(trades):4d} trades, "
              f"sum R = {sum(r for _, r in trades):+.1f}")

    # ---- PBO across the preset family (CSCV on aligned per-trade R) ----
    # Align by truncating to the shortest series so the matrix is rectangular.
    series = {p: np.array([r for _, r in tr]) for p, tr in results.items()
              if len(tr) >= 16}
    pbo_res = None
    if len(series) >= 2:
        min_len = min(len(s) for s in series.values())
        n_splits = 16 if min_len >= 16 else (min_len // 2) * 2
        aligned = {p: s[:min_len] for p, s in series.items()}
        pbo_res = pbo_from_returns_matrix(aligned, n_splits=n_splits)
        print(f"\nPBO across {len(aligned)} presets "
              f"(aligned to {min_len} trades, {n_splits} blocks): "
              f"{pbo_res['pbo']:.1%}")

    # ---- Full IS/OOS report for the champion preset ----
    champ = args.champion if args.champion in results else args.presets[0]
    trades = results[champ]
    ts = [t for t, _ in trades]
    r = [r_to_account_return(r) for _, r in trades]   # fractional account returns
    tpy = trades_per_year(ts)
    is_r, oos_r = is_oos_split_by_date(ts, r, args.boundary)

    # DSR trial count = number of presets we searched over; SR variance across them.
    preset_srs = []
    for p, tr in results.items():
        rr = np.array([x for _, x in tr])
        if rr.size >= 2 and rr.std(ddof=1) > 1e-12:
            preset_srs.append(rr.mean() / rr.std(ddof=1))
    sr_var = float(np.var(preset_srs, ddof=1)) if len(preset_srs) >= 2 else 0.25

    report = consolidated_report(
        r, name=f"ORB {champ} (XAU 5m, {int(RISK_PER_TRADE*100)}% risk/trade)",
        periods_per_year=max(1, round(tpy)),
        is_returns=is_r, oos_returns=oos_r,
        n_trials=len(results), sr_variance_across_trials=sr_var,
        trades_per_year=tpy, pbo_result=pbo_res,
    )
    print("\n" + format_report(report))
    print(f"\nNote: returns are per-trade account returns at "
          f"{int(RISK_PER_TRADE*100)}% risk/trade (R-multiple x risk); "
          f"annualization uses the observed trade frequency "
          f"(~{tpy:.0f} trades/yr). IS = before {args.boundary}, OOS = on/after. "
          f"DSR deflates for {len(results)} presets searched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
