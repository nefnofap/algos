# Institutional Trend Following — SMO Framework

**Structure + Momentum + Order Flow** by Jash.

A trade fires only when **three layers agree**. This is a confluence engine: no
single indicator decides anything; the structure (WHERE), momentum (WHEN), and
order-flow (GO / NO-GO) layers must all line up before risk is committed.

## The SMO concept

| Layer | Question | Tooling | Logic |
|-------|----------|---------|-------|
| **Structure** | WHERE are we? | Volume Profile / auction state | POC, VAH/VAL value area, LVN/HVN nodes. In *balance* → fade edges; *out of balance* (OOB) → trend-follow. |
| **Momentum** | WHEN to act? | Hull Moving Average | Rising Hull → +1 trend, falling → −1. Direction gates entries. |
| **Order Flow** | GO / NO-GO? | Footprint (delta, stacked imbalances, absorption) | Stacked diagonal imbalances and absorption confirm or veto the entry. With no tick data a synthetic delta proxy is used. |

A signal is **tradeable** only when the weighted confluence score (out of 100)
clears `min_confluence_confidence` (default 0.70) **and** a trend exists.

### Confluence scoring (out of 100)

| Component | Points | Condition |
|-----------|--------|-----------|
| Trend     | 30 / 15 | 30 if Hull trend agrees with order-flow signal; 15 if trend present but flow weak |
| Auction   | 30 / 10 | 30 if out of balance (OOB); 10 if in balance |
| Location  | 20 | within 0.5% of VAH / VAL / an LVN |
| Order Flow| 20 / 10 | 20 if stacked imbalances ≥ 3; 10 if ≥ 1 |

`confidence = score / 100`.

## Install

```bash
pip install -r requirements.txt
```

`yfinance` is optional and only used as a live/historical data source. **The
synthetic backtest runs fully offline.**

## Usage

```bash
# Synthetic backtest (standalone, no network)
python scripts/run_synthetic_backtest.py

# CLI — synthesize data
python main.py --bars 1500 --seed 7

# CLI — load your own OHLCV CSV (columns: open, high, low, close, volume [, timestamp])
python main.py --csv path/to/data.csv

# CLI — optional yfinance source (falls back to synthetic if offline)
python main.py --symbol SPY --period 60d --interval 1h

# Tests
python -m pytest tests/ -q
```

On Windows set `PYTHONIOENCODING=utf-8` if printing non-ASCII.

## Layout

```
trend_following_algo/
├── algorithm/
│   ├── schemas.py            # Tick, OHLCVBar, FootprintBar, VolumeProfile, TradeSignal
│   ├── trend_detection.py    # Hull MA (correct WMA weights), label_trend, ATR
│   ├── footprint.py          # stacked imbalances, absorption, tick aggregation, divergence
│   ├── volume_profile.py     # Steidlmayer value area, auction state, structural gaps
│   ├── risk_management.py    # stops, trailing stops, position sizing
│   ├── signal_generation.py  # confluence scoring, entry/exit signals
│   └── main_algo.py          # InstitutionalTrendAlgo.run_bar orchestration
├── backtest/
│   ├── engine.py             # BacktestEngine + metrics (pnl per trade)
│   └── synthetic_data.py     # standalone trending+ranging OHLCV generator
├── tests/test_algo.py        # 25+ pytest tests
├── scripts/run_synthetic_backtest.py
├── main.py
├── config.yaml
└── requirements.txt
```

## Parameters

| Parameter | Default |
|-----------|---------|
| `hull_period` | 20 |
| `atr_period` | 14 |
| `imbalance_ratio` | 3.0 |
| `min_stacked_imbalances` | 3 |
| `absorption_volume_threshold` | 2.0 |
| `stop_loss_atr_multiplier` | 1.5 |
| `trailing_stop_atr_multiplier` | 1.0 |
| `trail_threshold_pct` | 0.01 |
| `fallback_pct` | 0.004 |
| `risk_per_trade_pct` | 0.01 |
| position size | min 1 / max 10 |
| `value_area_percentage` | 0.70 |
| `lvn_threshold` / `hvn_threshold` | 0.5x / 1.5x mean row volume |
| `min_confluence_confidence` | 0.70 |
| `min_rr` | 2.0 (fixed 2:1 TP) |
| `account_balance` | 10000 |

**Contract multipliers:** ES 50, NQ 20, NIFTY 50, BANKNIFTY 25.

## v1 vs v2

v1 is the implemented baseline. **v2 enhancements are designed and implemented as
optional flags, all OFF by default** (so default behavior is exactly v1). Enable
them in `config.yaml` under `v2:` or via `InstitutionalTrendAlgo(v2_*=True)`.

| v2 enhancement | Flag | What it does |
|----------------|------|--------------|
| ATR-percentile regime filter | `v2_atr_regime_filter` | Skip when ATR is in the bottom (chop) or top (panic) percentile |
| Multi-timeframe Hull confirm | `v2_mtf_hull` | A slower Hull MA must agree with the fast trend |
| HVN-aware take-profit | `v2_hvn_take_profit` | Target the nearest opposing HVN instead of a blind 2R |
| Breakeven → ATR trail | `v2_breakeven_trail` | Move to breakeven at +0.5R, then ATR-trail at +1R |
| Anti-proximity filter | `v2_anti_proximity` | Reject entries with too little room to the target |

## Bug fixes applied vs the verbatim v1 spec

1. **WMA normalization** divides by the triangular weight sum `n(n+1)/2`, not `period`.
2. **VAH/VAL** use the canonical Steidlmayer value area (expand outward from POC
   toward the higher-volume side until 70% captured), not `idxmin/idxmax` on a mask.
3. `check_exit_conditions` reads `auction_state` (typo `audit_state` fixed).
4. `TradeSignal` includes `timestamp` and `exit_price`.
5. Price levels are **plain dicts** (un-nested from `FootprintBar`), keys:
   `price, buy_volume, sell_volume, delta, total_volume, imbalance_ratio, is_imbalanced`.
6. The backtest **computes and stores `pnl` per closed trade**.

## Caveat

⚠️ **Order flow here is a synthetic proxy** (delta = close[-1] − close[-2]) unless
you supply real tick data. Real, exchange-sourced tick/footprint data is required
for any live use. The bundled backtest runs on **synthetic data** for
demonstration only.

**This is not investment advice.** Markets carry risk of loss; use at your own
risk.
