# LVN Reaction Strategy — Advanced Research (round 2)

Deeper pass beyond `RESEARCH_IMPROVEMENTS.md`. Covers four levers that
materially change the strategy and how it's validated: regime gating, order-
flow/delta confirmation, meta-labeling, and data.
New reusable code lives in `05-Resources/backtest_engine/minibt/`.

---

## 1. Regime gating answers the breakout-vs-fade question

The single biggest v1 mistake was trading one direction (breakout) in all
conditions. Research is unanimous: trend-following dies in ranges and mean-
reversion dies in trends — match the setup to the regime.

- **Trend regime** (ADX > ~25, high Kaufman efficiency ratio): take the **LVN
  breakout / continuation** through the node.
- **Range regime** (ADX < ~20): take the **fade back toward the prior HVN/POC**
  when price rejects the LVN edge. Trade the edges, not the chop middle.
- **Volatile chop** (low ADX + ATR >> its average): **stand aside** — breakouts
  fail, fades whipsaw; this regime has the worst edge.

Empirical check on our own data: classifying GC=F 5m over the last ~70 days
gives **~89% range, ~11% trend, ~1% chop**. That strongly implies the *fade*
setup should be the workhorse on gold intraday, not the breakout — consistent
with why v1 (breakout-only) bled.

Implemented: `minibt/regime.py` — `classify()` → 'trend'/'range'/'chop' from
ADX + efficiency ratio + normalized ATR. Use it as an entry gate.

---

## 2. Order-flow / delta confirmation without a footprint feed

SPEC §7 wants footprint/absorption/delta. You don't need a paid order-flow feed
to approximate it: classify each *lower-timeframe* candle as up- or down-volume
(close vs open / prior close) and sum the signed volume into the higher bar.
That's the standard CVD proxy — modeled, not exchange-native, but useful.

Use it two ways:
- **Breakout confirmation:** require the breakout bar's delta to agree with the
  break direction AND volume ≥ ~1.5× average. No delta thrust → likely false.
- **Fade / absorption:** price pushes into the LVN edge but delta *fails to
  follow* (or reverses) = absorption → fade signal. "Price up, delta down" is
  the classic distribution divergence.

Caveat: it's an approximation from candle structure, not bid/ask. In Pine use
`ta.requestUpAndDownVolume()`; in Python aggregate 1m→5m (yfinance only serves
~7 days of 1m, so for history use a 1m/tick CSV vendor, or a crude per-bar
proxy `(close-open)/(high-low) * volume`).

---

## 3. Meta-labeling — a secondary model that filters the LVN signal

This is the highest-upside upgrade and it fits your existing LightGBM/Optuna
`ml_trading_bot` stack. Idea (López de Prado): keep the LVN rule as the
**primary** model deciding *direction*; train a **secondary** classifier to
decide *whether to take* each signal. It improves precision and suppresses
false positives — published results show meaningful OOS precision/accuracy
gains from exactly this combination of triple-barrier + meta-labeling.

Workflow (all scaffolded in `minibt/labeling.py`):
1. Generate LVN primary signals (side = +1/-1) at each acceptance/rejection.
2. Label each with the **triple-barrier method**: first of {take-profit,
   stop-loss, time-limit} hit → meta_label 1 (won) / 0 (lost). Barrier widths
   scale with rolling volatility.
3. Build features as of the signal bar (regime, delta, ATR, distance to
   POC/VAH/VAL, session, recent momentum) — `basic_features()` is a starter.
4. Train a classifier (LightGBM) with **purged CV** (`validation.purged_kfold`)
   to predict meta_label; only take signals above a probability threshold, and
   optionally size by that probability.

This directly converts the LVN model from "take every acceptance close" to
"take only the acceptances the model expects to work."

---

## 4. Data — the real bottleneck

yfinance caps at ~60d of 5m and ~7d of 1m, giving only tens of trades per
instrument — far too few for any of the statistics above to be trustworthy.
For a real test you need multi-year intraday:
- **5m bars, multi-year**: a historical CSV vendor (the approach `orb_strategy`
  used). Several commercial and semi-free providers exist for futures/FX 1m–5m
  history — pick one, verify license, and cache to CSV.
- **1m / tick** (for the delta proxy and finer fills): a tick vendor; gold
  futures (GC) has real volume, spot XAU does not.
Develop on the **pooled asset class** (gold + indices + oil + metals), not gold
alone — fitting one symbol is how you curve-fit.

---

## 5. Recommended build order (v3)

1. **Regime gate** (`regime.classify`) → branch: trend⇒breakout, range⇒fade,
   chop⇒skip. Re-run multi-instrument. Expect the fade branch to carry gold.
2. **Volume + delta confirmation** on entries (from `RESEARCH_IMPROVEMENTS.md`
   change A + §2 here).
3. **Triple-barrier + meta-label filter** (`labeling.py` → LightGBM, purged CV).
   Take only high-probability signals; size by probability.
4. **Source multi-year pooled data**; final validation = walk-forward + CPCV +
   PBO + DSR. Only then paper trade.

---

### Sources consulted (June 2026)
Meta-labeling / triple-barrier: López de Prado *AFML*; Hudson & Thames (Singh &
Joubert, "Does Meta-Labeling Add to Signal Efficacy?"); Quantreo; MQL5 ML
blueprint; Sefidian. Order-flow/delta: Bookmap, LuxAlgo CVD, TradingView CVD/
requestUpAndDownVolume docs. Regime: TradeWink, Monster Trading Systems,
Aron/Medium (ADX/Hurst/efficiency-ratio/choppiness). Data/pitfalls: prior round
(QuantifiedStrategies, Coriva, de Prado).
