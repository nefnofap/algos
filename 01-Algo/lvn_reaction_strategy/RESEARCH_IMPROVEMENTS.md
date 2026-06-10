# LVN Reaction Strategy — Research-Driven Improvements (v2 plan)

Synthesis of volume-profile / LVN trading research + robust-backtesting
methodology, turned into concrete changes. Context: the v1 multi-instrument run
(see `01-Memory` session note) lost on 4 of 5 instruments (PF 0.38–1.16, win
14–27%). The research explains *why* and *what to change*.

---

## 1. Why v1 failed (and it was predictable)

The literature is consistent on three points the v1 entry ignored:

- **LVNs are low-friction breakout corridors, not by themselves reversal
  zones.** Price moves *fast* through an LVN; the reactive part is the LVN
  **edge it shares with an HVN**. If price holds at that edge → reversal likely;
  if it fails → swift continuation through. v1 treated the whole LVN as a single
  acceptance level and entered on any close beyond it.
- **LVN breakouts have high false-breakout risk.** Practitioners therefore (a)
  require **volume confirmation ≥ ~1.5× the recent average** on the breakout,
  (b) demand **2:1 R:R or better** (not 1.5), and (c) **cut size ~50%**. v1 had
  *none* of these — no volume gate, 1.5 RR, full size. It systematically bought
  the false breakouts.
- **HVNs are the mean-reversion magnets.** The cleaner reversion trade is a
  *fade back toward the prior HVN/POC*, not a breakout through the LVN. v1 only
  ever traded the breakout direction.

Net: v1 implemented the *weakest* reading of the spec and omitted the standard
confirmations. The negative result is information, not failure.

---

## 2. Concrete v2 rule changes

### A. Add volume confirmation (highest-priority fix)
Only accept a breakout bar whose volume ≥ `vol_mult` × rolling-mean volume
(start `vol_mult = 1.5`, rolling window ~20 bars). No volume surge → no trade.

### B. Split the model into two explicit setups, tested separately
- **Breakout (continuation):** close beyond the far LVN edge *with* volume
  confirmation → trade through, target = next HVN/POC beyond. RR ≥ 2.0, size ×0.5.
- **Fade (reversion):** price reaches the LVN edge shared with an HVN, shows
  rejection (wick + close back inside), low/with-trend volume → fade back toward
  the prior HVN/POC. This is the likely cleaner edge; test it as a first-class
  variant, not an afterthought.

### C. Value-Area context
Compute VAH/VAL/POC for the profile. Bias: breakouts taken when price is leaving
the value area (acceptance away); fades favoured when price pokes a VA edge and
rejects. Skip trades inside the value-area "chop" middle.

### D. Targets by setup
- Breakout target = next HVN / POC in the breakout direction (current logic OK).
- Fade target = prior HVN / POC / VAL/VAH the move came from (mean-reversion).

### E. Keep the feasible confirmations from SPEC §7, drop the infeasible
HTF-trend, session, candle-close: keep. Footprint / delta / absorption: require
true order-flow data — defer to a data source that has it, or approximate delta
via lower-timeframe up/down volume. Don't fake it.

### F. RR and sizing
Breakouts RR ≥ 2.0 and half size; fades can run RR ~1.5–2.0 at normal size.
Standing risk band unchanged: 0.15–0.20% equity per trade (×0.5 for breakouts).

---

## 3. Fix the validation, not just the strategy

The v1 run had 16–64 trades per instrument — far too few to trust *any* metric.
Before believing a v2 result:

- **Data:** yfinance maxes at ~60d of 5m. For a real test get multi-year 5m
  from a CSV vendor (the approach `orb_strategy` used). More instruments + more
  years = more independent decisions.
- **Develop across the asset class, not one symbol** (de Prado): fit the model
  on the *pooled* gold/index/oil/SPY set, not gold alone — reduces the chance of
  curve-fitting to one instrument's quirks.
- **Run the full ladder** now available in `05-Resources/backtest_engine`:
  walk-forward for OOS honesty, **CPCV → PBO**, and **PSR + DSR** with an honest
  trial count. A v2 that doesn't clear PSR ≳ 0.95 and PBO ≲ 0.2 after a real
  parameter search is not ready, no matter how good the equity curve looks.
- **Costs slightly pessimistic**, gaps fill at the open (the `minibt` engine
  does next-bar-open fills; the v1 engine fills at signal close — re-run under
  next-open to see how much of any edge is execution-optimism).

---

## 4. Suggested build order

1. Port v1 logic onto the `minibt` engine (next-bar fills, free PSR/DSR/WF/PBO).
2. Add volume confirmation (change A) — re-run the multi-instrument set. This
   alone should cut the false-breakout bleed.
3. Implement the fade variant (change B) and A/B it against the breakout variant
   on the same data. Hypothesis: fade > breakout on these instruments.
4. Add Value-Area context + per-setup targets (C, D).
5. Source multi-year 5m data; re-run with walk-forward + CPCV + PBO + DSR.
6. Only then consider parameter tuning — and immediately re-check PBO/DSR, since
   every config you try raises the overfitting bar.

---

## 5. Parameters to expose for the v2 sweep (and sensitivity-test)

`vol_mult` (1.2–2.0), `min_rr` (1.5–3.0 per setup), `band_mult` (LVN edge
width), `hvn_lvn_ratio` (2.0–3.0), `swing_len`, `num_bins`, `touch_win`,
breakout size multiplier (0.3–0.6). Perturb each ±1 step after selection; a
result that only works at one exact setting is noise, not edge.

---

### Sources consulted (June 2026)
Volume-profile / LVN trading: TradingSim, Alchemy Markets, Angel One, TradeZella
(Carmine), JournalPlus, FTMO/OANDA. Robust backtesting: Bailey & López de Prado
(PBO/CSCV, Deflated Sharpe), López de Prado *Advances in Financial ML* (purging/
embargo/CPCV), ScienceDirect 2024 CV comparison, QuantInsti. Pitfalls:
QuantifiedStrategies, Coriva, Traders Agency, LuxAlgo.
