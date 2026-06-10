# Trend Following Algorithm (SMO) — Kiro Conversation Record

> Reconstructed from `conversation_raw.txt` (the original chat with app.kiro.dev,
> which hit its monthly usage limit before finishing). This document captures
> what was discussed and decided, and notes how the code in this folder was
> rebuilt afterward.

---

## 1. What this project is

**Institutional-Grade Trend Following Algorithm** — the **SMO framework
(Structure + Momentum + Order Flow)**. Class `InstitutionalTrendAlgo`.
Author: Jash. Version 1.0.

A three-layer confluence trend-follower. A trade fires only when all three
layers agree:

| Layer | Question | Implementation |
|---|---|---|
| **Structure** | WHERE? | Volume Profile / Auction Market Theory (POC, VAH, VAL, LVNs, HVNs) |
| **Momentum** | WHEN? | Hull Moving Average trend direction |
| **Order Flow** | GO/NO-GO? | Footprint analysis (delta, stacked imbalances, absorption) |

### Trading logic
- **Trend:** Hull MA (period 20). `HMA = 2·WMA(n/2) − WMA(n)`. Trend = +1 if
  `hull[-1] > hull[-2]`, else −1.
- **Entry:** confluence confidence ≥ 0.70 from a weighted 4-layer score
  (trend+orderflow 30, auction state 30, location at key level 20, order-flow
  quality 20). Must be out-of-balance (price > VAH = bullish_oob, < VAL =
  bearish_oob); ideally at a key level; ≥3 stacked imbalances at 3:1 preferred.
- **Stop:** ATR-based, entry ∓ 1.5×ATR, with a 0.4% percentage floor.
- **Take profit:** fixed 2:1 R:R.
- **Trailing:** once +1% from entry, tighten to 1.0×ATR; ratchet only.
- **Exits:** stop, take-profit, trend reversal (Hull flip), or order-flow
  reversal (exhaustion divergence).

**Instruments:** primary ES; also NQ, NIFTY, BANKNIFTY. Sessions: Asian, London,
NIFTY. Backtested on SPY/QQQ 5m, ES/NIFTY daily, BTC 1h.

---

## 2. Tech stack

Python, pandas ≥2.0, numpy ≥1.24, pyyaml, matplotlib, plotly, scipy, pytest.
Data via yfinance (optional). **No real tick data** — order flow uses a
synthetic proxy (delta inferred from close position in bar range). No broker/API
wired.

---

## 3. Module structure & parameters

```
algorithm/
  schemas.py            # Tick, OHLCVBar, FootprintBar, VolumeProfile, TradeSignal
  trend_detection.py    # WMA, Hull MA, ATR, trend strength
  footprint.py          # tick→footprint, stacked imbalances, absorption, divergence
  volume_profile.py     # POC/VAH/VAL/LVN/HVN, auction state, gap classification
  risk_management.py    # ATR stop, trailing ratchet, % risk sizing
  signal_generation.py  # 4-layer confluence + entry/exit
  main_algo.py          # InstitutionalTrendAlgo orchestrator
backtest/engine.py      # bar-walking engine + metrics
```

### Parameters

| Parameter | Value |
|---|---|
| hull_period | 20 |
| atr_period | 14 |
| imbalance_ratio | 3.0 (3:1) |
| min_stacked_imbalances | 3 |
| absorption_volume_threshold | 2.0× avg level vol; delta < 10% of level vol |
| stop_loss_atr_multiplier | 1.5 |
| trailing_stop_atr_multiplier | 1.0 |
| trail_threshold_pct | 0.01 (1% activates trail) |
| fallback_pct (min stop) | 0.004 |
| risk_per_trade_pct | 0.01 (1%) |
| position size | min 1, max 10 |
| value_area_percentage | 0.70 |
| lvn / hvn threshold | <0.5× / >1.5× mean level vol |
| min_confluence_confidence | 0.70 |
| min R:R | 2.0 |
| account_balance | $10,000 |
| contract multipliers | ES 50, NQ 20, NIFTY 50, BANKNIFTY 25 |

### v1 backtest results (synthetic-orderflow proxy)
SPY 5m 60d: +3.08%, PF 1.18, Sharpe 0.21. QQQ 5m 60d: +5.45%, PF 1.21.
ES 1d 5y: +3.66%, PF 1.15. NIFTY 1d: **−11.6%, PF 0.75** (loses on mean-reverting
Indian indices). BTC/NIFTY-at-$10k: 0 trades (correct sizing fail-safe).

### v2 enhancements (designed; implemented optionally, off by default)
Rolling volume profile, real synthesized-tick footprint, ATR-percentile regime
filter (skip chop/panic), multi-timeframe Hull confirmation, HVN-aware take-profit,
breakeven stop at +0.5R then ATR-trail at +1R, anti-proximity filter.
v2 results: PF 1.21→1.93 on tradeable data; win rate +7–13pp; max DD cut 60–80%;
trade count down 70–85% (regime filter).

---

## 4. Where the conversation left off

The session hit Kiro's **monthly usage limit** while running **Tasks #17 + #18:
the full IS 2020–2023 / OOS 2024–2025 runner.** The file `is_oos_report.py` had
just been edited and the command to run it **failed with the limit error.**

Completed before the cutoff: v1 repo (20 tests), backtest suite across 11
datasets, v2 upgrades (39 tests), v1-vs-v2 head-to-head, risk-metrics module,
PSR+DSR, PBO via CSCV, CPCV.

**Promised but NOT delivered:** the IS/OOS split report (`is_oos_report.py` never
ran), the consolidated metrics dashboard for the 2020–23 / 2024–25 windows, and
the GitHub push (Kiro asked twice for owner+repo; never supplied — everything was
local-only in the sandbox).

---

## 5. What was done afterward (this session, 2026-06-07)

⚠️ The sandbox was lost and **nothing was pushed to GitHub**, so the algorithm was
**rebuilt from the verbatim v1 code** quoted in the conversation log, with the
**6 documented bug-fixes applied**:

1. **WMA normalization** — denominator is `n·(n+1)/2`, not `period`.
2. **VAH/VAL** — canonical Steidlmayer expansion (expand from POC to 70%), not
   idxmin/idxmax on a cumulative mask.
3. Typo fix: `check_exit_conditions` uses `auction_state` (not `audit_state`).
4. `TradeSignal` gains `timestamp` and `exit_price`.
5. `FootprintBar` price levels are **plain un-nested dicts** (can't nest dataclasses).
6. Backtest **computes and stores `pnl`** per closed trade.

Built and tested in this folder:

```
trend_following_algo/
├── algorithm/{schemas,trend_detection,footprint,volume_profile,
│              risk_management,signal_generation,main_algo}.py
├── backtest/{engine,synthetic_data}.py
├── tests/test_algo.py
├── scripts/run_synthetic_backtest.py
├── main.py, config.yaml, requirements.txt, README.md
```

- **27 pytest tests pass** (correct WMA weights, ATR, value-area ≈70% sum,
  stacked imbalances, absorption, auction transitions, stop long/short + floor,
  trailing ratchet, sizing clamps, confluence threshold, full run_bar + backtest).
- Synthetic backtest (2000 bars, seed 42): 400 trades, 63% WR, +18.4% return,
  PF 7.31, Sharpe 11.8.
  ⚠️ These look strong only because the generator produces clean alternating
  regimes the synthetic order-flow proxy fits well — **not indicative of live
  performance.**
- v2 enhancements implemented as flags (all default off = v1 behavior); verified
  they run when toggled (trades 144→102).

---

## 6. Open TODOs

1. **Run the IS/OOS report** — finish 2020–2023 (IS) vs 2024–2025 (OOS) with the
   full metrics suite (Sharpe, Sortino, Calmar, Deflated Sharpe, PSR, Profit
   Factor, CAGR, Pain Index, skew, kurtosis, Beta, Alpha, IR, PBO, CPCV).
2. **Real tick data** — the #1 signal-quality bottleneck; the whole footprint
   layer runs on a synthetic proxy. Current win-rate/PF should be treated as a
   lower bound (and the synthetic numbers above as upper-bound fiction).
3. **Parameter sweep / walk-forward** — find robust ranges for hull_period,
   confluence threshold, ATR multiplier.
4. **Regime dependence** — loses on NIFTY (mean-reverting); needs a regime
   classifier or per-market recalibration (v2's ATR-percentile filter is a start).
5. **Push to GitHub** + **live execution layer** (specified but unbuilt).

---

## 7. How to run

```bash
# from inside trend_following_algo/
set PYTHONIOENCODING=utf-8
python -m pytest tests/ -q
python scripts/run_synthetic_backtest.py
python main.py --bars 1500 --seed 7
```

*Synthetic / proxy order-flow only — real tick data needed for live.
Not investment advice.*
