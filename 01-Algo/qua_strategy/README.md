# qua_strategy — QML / MPL institutional model (Python port)

Python port of [`qml_strategy.pine`](qml_strategy.pine) (from GitHub
`nefnofap/qua`). Ported 2026-06-09 so the strategy can be backtested locally
alongside the other 01-Algo strategies. The original Pine README is kept as
[`PINE_README.md`](PINE_README.md).

## What it does

A Quasimodo / QML reversal model:
BOS → trend bias → Sign-of-Weakness wick cluster → **final liquidity sweep** of
the prior swing → **QML level** (swing high/low just before the sweep) →
**CHoCH** confirmation (break of the established internal extreme) → Order-Block
POI + Fair-Value-Gap confluence → limit entry at the QML (or 50%-OB equilibrium),
SL beyond the sweep extreme + ATR buffer, TP at external-range liquidity, with a
break-even shift at 1R.

## Files
- `smc.py` — shared SMC primitives (pivots, ATR/RMA, FVG, overlap), also used by
  `../liq_strategy`. Unit-tested in `tests/test_smc.py`.
- `strategy.py` — the bar-walked state machine + pending-limit fill model.
- `run_backtest.py` — runs on real gold data, emits the standard metric set.

## Run
```bash
# from inside 01-Algo/
python -m qua_strategy.run_backtest --start 2018-01-01 --tf 1h
python -m pytest qua_strategy/tests -q
```

## Differences from the Pine source (read before trusting numbers)
1. **Sizing.** Pine used `percent_of_equity = 1` (1% *notional*). This port risks
   `risk_pct` of equity per trade (default **1%**), qty = risk / stop-distance, so
   a trade returns `risk_pct × R`. Makes return%/Sharpe comparable to the other
   strategies under the project's "1%/trade" framing.
2. **CHoCH neckline fix.** The Pine computed `ta.lowest(low, len)` *including the
   current bar*, so `close < neckline` was impossible and its CHoCH path never
   fired (zero trades). This port computes the neckline over the *established*
   bars (excluding the current bar), matching the stated intent. **This is a
   deliberate correction of a latent Pine bug**, not a faithful reproduction of
   its (non-)behaviour.
3. **Fills.** Limit entry fills when price trades through it; SL/TP checked per
   bar with stop-priority when both touch in one bar. No intrabar tick path.
4. **Costs.** Commission/slippage omitted in this first pass (Pine had 0.02%/side).

## First-pass result (XAU 1h, 2018→2026, 1%/trade)
Unprofitable with literal Pine parameters: ~100 trades, ~10% win rate, avg win
+2.25R but ~90% stop-outs → negative expectancy. The far external-liquidity
target gives too low a hit rate on gold 1h. Not tuned — see the consolidated
table in `../backtests_all/`.
