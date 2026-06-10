"""Run all six strategies on real gold data and print one comparison table.

Each strategy runs in its own **subprocess** for isolation: several of the repos
ship a top-level ``backtest``/``algorithm`` package, so importing them into one
interpreter would collide in ``sys.modules``. Every runner writes a
``result.json`` (a serialized StrategyResult) into its output dir; this
orchestrator collects them, plus builds ORB's result from its native trade log.

    python -m backtests_all.run_all                 # full run (~3 min)
    python -m backtests_all.run_all --quick         # short windows, for a smoke test

Caveats are intrinsic to the inputs, not bugs — see the printed footnotes and
each strategy's README. In particular the qua/liq ports are logic-approximations
of Pine (not bit-exact), and hodlod's compounded return is not trustworthy
(stale-favorable entry fills; treat win%/avgR as the signal, not return%).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from backtests_all import report
from backtests_all.report import StrategyResult

ALGO_ROOT = Path(__file__).resolve().parent.parent
DATA = ALGO_ROOT / "summarized results" / "data" / "XAUUSD_5m.csv"
RESULTS = Path(__file__).resolve().parent / "results"


def _py(*args: str) -> list[str]:
    return [sys.executable, *args]


def _run(cmd: list[str], cwd: Path) -> bool:
    print(f"\n>>> {' '.join(str(c) for c in cmd)}  (cwd={cwd.name})", flush=True)
    r = subprocess.run(cmd, cwd=str(cwd))
    return r.returncode == 0


def _load_result(path: Path) -> StrategyResult | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    d = data[0] if isinstance(data, list) else data
    return StrategyResult(**d)


def _orb_result(out_dir: Path, risk_pct: float = 0.01) -> StrategyResult | None:
    """Build ORB's StrategyResult from its native trade log + summary.json.

    avgR/win%/Sharpe come from the per-trade r-multiples; return%/maxDD use the
    native engine's summary (it models the 50%-partial-at-1R, which a
    compound(1%·R) reconstruction would overstate).
    """
    trades_csv = out_dir / "XAU_trades.csv"
    if not trades_csv.exists():
        return None
    rs, ts = [], []
    with trades_csv.open() as f:
        for row in csv.DictReader(f):
            try:
                rs.append(float(row["r"]))
                ts.append(row["entry_ts"])
            except (KeyError, ValueError):
                continue
    if not rs:
        return None
    returns = [risk_pct * r for r in rs]
    nat_ret = nat_dd = None
    summ = out_dir / "summary.json"
    if summ.exists():
        try:
            s = json.loads(summ.read_text())
            s0 = s[0] if isinstance(s, list) else s
            nat_ret = s0.get("return_pct")
            nat_dd = s0.get("max_drawdown_pct")
        except Exception:
            pass
    years = None
    try:
        import pandas as pd
        idx = pd.to_datetime(ts)
        years = (idx.max() - idx.min()).days / 365.25
        window = f"{idx.min().date()}..{idx.max().date()}"
    except Exception:
        window = "n/a"
    return report.summarize_trades("orb (v2t)", "5m", window, returns,
                                   risk_pct=risk_pct, years=years,
                                   native_return_pct=nat_ret,
                                   native_max_dd_pct=nat_dd,
                                   note="native engine; preset v2t; risk=1.00%/trade")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Backtest all six strategies on gold")
    ap.add_argument("--quick", action="store_true",
                    help="short windows for a fast smoke test")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--xau-1h", default=str(Path(__file__).resolve().parent.parent
                                            / "summarized results" / "data" / "XAUUSD_5m.csv"))
    args = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = args.data

    # Per-strategy start dates (heavier walks use later starts; see READMEs).
    s_orb = "2022-01-01" if args.quick else "2018-01-01"
    s_qua = "2022-01-01" if args.quick else "2018-01-01"
    s_liq = "2023-01-01" if args.quick else "2020-01-01"
    s_trd = "2022-01-01" if args.quick else "2018-01-01"
    s_hod = "2023-01-01" if args.quick else "2020-01-01"
    s_pbk = "2020-01-01" if args.quick else "2015-01-01"

    orb_out = ALGO_ROOT / "orb_strategy" / "results_real"
    qua_out = ALGO_ROOT / "qua_strategy" / "results"
    liq_out = ALGO_ROOT / "liq_strategy" / "results"
    trd_out = ALGO_ROOT / "trend_following_algo" / "results_real"
    hod_out = ALGO_ROOT / "hod_lod_algorithm" / "results_real"
    pbk_out = ALGO_ROOT / "external" / "pullback-algo" / "backtest" / "results_real"

    results: list[StrategyResult] = []

    # 1) ORB (native runner)
    _run(_py("-m", "backtest.run_backtest", "--data", data, "--output",
             str(orb_out), "--preset", "v2t", "--risk-pct", "1.0",
             "--start", s_orb), cwd=ALGO_ROOT / "orb_strategy")
    r = _orb_result(orb_out)
    if r:
        results.append(r)

    # 2) qua (QML)
    _run(_py("-m", "qua_strategy.run_backtest", "--data", data, "--tf", "1h",
             "--start", s_qua, "--output", str(qua_out)), cwd=ALGO_ROOT)
    results.append(_load_result(qua_out / "result.json"))

    # 3) liq-strat (A+)
    _run(_py("-m", "liq_strategy.run_backtest", "--data", data, "--chart-tf",
             "15m", "--htf-tf", "1h", "--start", s_liq, "--output",
             str(liq_out)), cwd=ALGO_ROOT)
    results.append(_load_result(liq_out / "result.json"))

    # 4) trend (SMO) — 4h to keep the full range tractable
    _run(_py("-m", "scripts.run_real_backtest", "--data", data, "--tf", "4h",
             "--start", s_trd, "--output", str(trd_out)),
         cwd=ALGO_ROOT / "trend_following_algo")
    results.append(_load_result(trd_out / "result.json"))

    # 5) hodlod (order-flow reversal, 5m sessions)
    _run(_py("-m", "examples.run_real_backtest", "--data", data, "--start",
             s_hod, "--output", str(hod_out)),
         cwd=ALGO_ROOT / "hod_lod_algorithm")
    results.append(_load_result(hod_out / "result.json"))

    # 6) pullback (CSV-fed)
    _run(_py("-m", "backtest.run_csv", "--data", data, "--tf", "1h", "--start",
             s_pbk, "--output", str(pbk_out)),
         cwd=ALGO_ROOT / "external" / "pullback-algo")
    results.append(_load_result(pbk_out / "result.json"))

    results = [r for r in results if r is not None]

    print("\n\n=================  CONSOLIDATED COMPARISON  =================")
    print("Real XAUUSD. Risk = each repo's default. avgR is in units of that")
    print("strategy's own per-trade risk. Sharpe annualized on a per-trade basis.")
    print("============================================================")
    table = report.print_table(results)
    report.write_json(results, RESULTS / "all_strategies_summary.json")
    (RESULTS / "all_strategies_table.txt").write_text(table)

    print("\nFootnotes / caveats:")
    print(" * qua, liq-strat: Python ports of Pine — logic approximations, NOT")
    print("   bit-exact. qua also corrects a latent Pine neckline bug (see README).")
    print(" * hodlod: compounded return% is NOT trustworthy (stale-favorable entry")
    print("   fills inflate it); read win%/avgR, and validate before believing it.")
    print(" * Different TFs/windows per strategy — cross-comparison is qualitative.")
    print(" * No walk-forward/PBO/DSR yet; 1%/trade backtest sizing, not the")
    print("   0.15-0.20%/session live rule. First pass only.")
    print(f"\nWrote {RESULTS / 'all_strategies_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
