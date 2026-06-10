# liq_strategy — A+ Advanced Liquidity (Python port)

Python port of [`aplus_liquidity_strategy.pine`](aplus_liquidity_strategy.pine)
(from GitHub `nefnofap/liq-strat`). Ported 2026-06-09 for local backtesting.
Original Pine README kept as [`PINE_README.md`](PINE_README.md).

## What it does

Multi-timeframe ICT/SMC liquidity model:
- **HTF (1h):** detect CHoCH → continuation BOS ("A-Type" structure); the POI is
  the last opposite-color HTF order block (demand for longs, supply for shorts).
- **Chart TF (15m):** wait for price to sweep engineered liquidity **and** tap the
  POI, inside a **London/New York session**, then confirm with an LTF fractal
  CHoCH + an engulfing candle → enter.
- **Risk:** SL beyond the swept extreme + ATR×0.15, TP at 3R, BE at 1R, 50% partial
  at 2R, chandelier trail (22, ×3) on the runner.

It imports the SMC primitives from `../qua_strategy/smc.py`.

## Run
```bash
# from inside 01-Algo/
python -m liq_strategy.run_backtest --start 2020-01-01 --chart-tf 15m --htf-tf 1h
# calibrate session windows to the feed's clock (broker CSV is not GMT):
python -m liq_strategy.run_backtest --session-shift -2
```

## Differences from Pine (read before trusting numbers)
1. **Sizing** risks `risk_pct`/trade (default **2%**, matching Pine
   `default_qty_value = 2`); a trade returns `risk_pct × R_net`, where `R_net`
   blends the 50% partial leg and the trailed runner leg.
2. **Fills** are bar-resolution with **stop-priority** when stop and target are hit
   in the same bar; no intrabar tick path.
3. **HTF alignment** consumes only HTF bars closed at/before the chart bar (no
   lookahead) — approximates Pine `request.security(... lookahead_off)`.
4. **Session timezone.** The broker CSV is **not GMT**. `--session-shift <hours>`
   maps bar time to the GMT session reference the Pine sessions assume. Default 0
   treats the feed clock as the session clock — **calibrate per feed** (London
   07:00-10:00, NY 12:00-15:00, Asia 00:00-06:00 blocked).
5. **Costs** omitted this first pass.

## First-pass result (XAU 15m/1h, 2020→2026, 2%/trade, shift=0)
~139 trades, ~38% win, mean −0.08R, PF 0.84 — marginally negative. The partial +
chandelier runner produces a spread of fractional-R outcomes (verified). Session
calibration (`--session-shift`) is the most likely lever; not tuned here. See the
consolidated table in `../backtests_all/`.
