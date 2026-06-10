# LVN Reaction Strategy

Trades reactions at **validated Low Volume Nodes (LVNs)** from a fixed-range
volume profile anchored to the latest confirmed HTF swing high → swing low.
An LVN is valid only when the nearest higher-volume area on *each* side is
≥ `hvnLvnRatio`× its own volume. Entry = a 5-minute candle CLOSE accepting
beyond the LVN border after a recent interaction; stop at the LVN border;
target at the next structural node (HVN → POC → swing).

## Status

| Piece | State |
|---|---|
| `SPEC.md` | ✅ Full strategy spec (16 sections + sources) |
| `pine/lvn_reaction.pine` | ✅ Pine v6 strategy — mechanical core, runs on TradingView's native tester |
| `backtest/` | ⬜ Not started (deliberately deferred) |
| `results/` | ⬜ — |

## Pine version

Paste `pine/lvn_reaction.pine` into the TradingView Pine Editor on a
**5-minute XAUUSD** chart and add to chart. Defaults: swing pivot 15,
48 profile bins, HVN:LVN ratio 2.5, HTF EMA-200 trend filter on, min RR 1.5,
0.20% risk/trade, ATR(14)×0.25 stop buffer.

**Implemented:** VP-LVN structure, nearest-valid-LVN tracking, 3-state
acceptance entries (bounce vs reclaim/failure tagged via `comment`),
border stop, next-node target, HTF-trend + session + RR filters, risk-%
sizing, zone/POC visuals.

**Deferred to the Python backtester (SPEC sec. 7, 13, 14):** footprint /
delta / order-flow confirmation, setup-type & session & year stat splits,
CPCV / PBO / DSR, Monte Carlo, slippage+commission modelling.

## Known approximations (Pine side)

- Volume profile bins by bar **HL2** (1 bin/bar), not full [low,high]
  distribution — coarse, same proxy used in `orb_strategy`.
- `ta.barssince` interaction tracking references the *current* LVN zone each
  bar; when the active LVN switches, the recent-path history is approximate.
- Profile rebuilds on each confirmed pivot, capped at `maxLookback` (500) bars.
- Risk-% sizing assumes $1/point per unit (true for XAU on TV).

These are fine for visual validation; the Python engine is where the real
statistical validation (and SPEC §12–14 metrics) will live.
