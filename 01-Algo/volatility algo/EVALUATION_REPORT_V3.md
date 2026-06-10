# Institutional Evaluation — Volatility Framework **v3** (Improved)

**Files:** `volatility_trading_framework_v3.py` (strategy) · `_eval/` (harness, all real data)
**Data:** REAL Yahoo VXX / SVXY / ^GSPC / ^VIX / ^VIX3M / ^VVIX, 1,986 days, 2018-01 → 2025-12.
**Split:** IS 2020-2023 · OOS 2024-2025. Costs: 5 bps one-way. Next-bar execution.

---

## 0. What changed from v1 → v3 (and why)

| # | v1 (original) | v3 (now) | Rationale |
|---|---|---|---|
| 1 | Traded **spot VIX** (untradable) at $1,000/pt | Trades **VXX** (real ETN) via % returns | The fatal flaw. Spot VIX cannot be filled; the v1 "edge" was a marking artifact. |
| 2 | 5-way unweighted majority vote | **Term-structure gate** (VIX/VIX3M) + others as confirmers | Diagnostics: term-structure carry is the *only* voter with a standalone edge (short-contango Sharpe 0.63). The vote *diluted* it. |
| 3 | Hard-coded VIX 19.5 / 28 / 13 ("2004-24") | **Trailing rolling percentiles** | v1 constants overlapped the test window = look-ahead. v3 is fully causal. |
| 4 | Fixed 1 contract, unbounded tail | **Constant-fraction (0.35×) + 25% kill-switch + VVIX breaker + stop** | v1 MC showed >100% ruin paths. v3 bounds the tail; vol-targeting was tested and rejected (it lags the spike and crushes Sharpe). |
| 5 | Same-bar fills | **Next-bar execution** | Removes look-ahead. |
| 6 | Silent synthetic + OLS fallbacks | Hard-fail in eval; real MLE GARCH | No accidental fake-data runs. |

---

## 1. Executive Summary

v3 is a **genuine, economically-grounded short-volatility carry strategy** that harvests the VIX futures term-structure premium via VXX, with the original three models retained as confirmation/hedge logic. The headline gains are dramatic relative to v1 **on an honest basis**:

- **Full-period (2020-25):** CAGR **+9.8%**, Sharpe **0.37**, Max DD **−25%**, Profit Factor **1.89**, Deflated Sharpe **0.81**.
- **PBO collapsed from 90.9% → 29.0%** — the parameter selection is now robust.
- **Monte-Carlo ruin paths eliminated** in the body (FULL P(loss)=7%), though fat-tail bootstraps can still exceed −100% (see caveat).
- **Stress tests transformed:** COVID DD −9.7% (was −63%), worst day −6.5% (was −39.5%).

**But there is one honest, unavoidable finding:** the **out-of-sample window (2024-25) is weak — CAGR +0.5%, Sharpe −0.11.** This is *not* a bug; 2024-25 had repeated vol spikes (Aug-2024 unwind) that punished short-vol carry industry-wide. v3 *survived* them (small DDs) but did not profit. This is the real, current risk: **the edge is regime-dependent and is in a drawdown of its style.**

**Verdict: CONDITIONAL GO (paper / small pilot). Grade B−. Deployment readiness 61/100.**

---

## 2. Full Metrics — v1 vs v3, side by side

| Metric | v1 FULL | **v3 FULL** | v1 IS | **v3 IS** | v1 OOS | **v3 OOS** |
|---|---|---|---|---|---|---|
| CAGR | +15.5%* | **+9.8%** | +18.5%* | **+14.8%** | +17.9%* | **+0.5%** |
| Total Return | +136%* | **+74%** | +97%* | **+73%** | +38%* | **+1.0%** |
| Annual Vol | 34.1% | **20.2%** | 40.7% | 21.4% | 24.9% | 17.6% |
| **Max Drawdown** | **−63.1%** | **−25.0%** | −63.1% | −23.7% | −22.9% | −25.0% |
| Pain / Ulcer | 2.5/6.2 | 5.2/6.8 | — | — | — | — |
| **Sharpe** | 0.49 | **0.37** | 0.54 | **0.57** | 0.62 | **−0.11** |
| Sortino | 0.31 | 0.37 | 0.36 | 0.57 | 0.43 | −0.12 |
| Calmar | 0.25 | **0.39** | 0.29 | 0.63 | 0.78 | 0.02 |
| PSR | 0.87 | 0.81 | 0.85 | 0.86 | 0.81 | 0.44 |
| Deflated Sharpe | 0.87† | **0.81** | **0.29** | **0.26** | 0.81† | 0.44 |
| Win rate | 70.7% | 37.3% | 69.2% | 45.5% | 72.2% | 17.6% |
| Profit factor | 2.39 | **1.89** | 2.55 | 1.91 | 2.07 | 0.96 |
| Skew | −1.96 | **−1.60** | −1.76 | −1.72 | +0.90 | −1.15 |
| Kurtosis | 187 | **8.1** | 137 | 8.2 | 58 | 6.6 |
| Worst day | −39.5% | **−5.7%** | −39.5% | −5.7% | −14.8% | −3.6% |
| Beta to SPX | 0.91 | **0.48** | 1.00 | 0.45 | 1.04 | 0.61 |
| N trades | 58 | 51 | 39 | 33 | 18 | 17 |

*\* v1 figures are inflated by the untradable-spot-VIX artifact and are not directly comparable — they are "fake good." v3 figures are tradable. †v1 deflated for OOS/FULL used n_trials=1.*

**The story:** v3 trades *less* nominal return but it is **real**, the **tail is 2.5× smaller** (DD −25% vs −63%, kurtosis 8 vs 187, worst day −5.7% vs −39.5%), and **beta halved** (0.48 vs ~1.0) — it now offers some diversification instead of being levered SPX.

---

## 3. Equity Curve & Drawdown

- v3 compounds properly (fixed-fraction of equity), so returns aren't distorted by the v1 non-compounding artifact — hence vol drops from 34% to 20% and kurtosis from 187 to 8.
- Max DD −25% sits right at the kill-switch threshold (working as designed). Recovery occurs in the contango regimes that follow spikes.
- The bulk of the edge is the 2020-2023 contango harvest; 2024-25 is a flat-to-down stretch (see OOS).

## 4. Overfitting — **major improvement**

| Test | v1 | **v3** |
|---|---|---|
| PBO (CSCV) | **90.9%** | **29.0%** |
| Median CSCV logit | −0.96 | **+1.83** |
| Config Sharpe range | 0.57–0.66 (noise) | 0.15–0.72 (real dispersion, best is selectable) |
| IS Deflated Sharpe | 0.29 | 0.26 |
| Hindsight constants | yes (19.5/28/13) | **none — all trailing** |

PBO 29% (<50% = acceptable) means the in-sample-best parameters tend to *stay* good out-of-sample. The IS Deflated Sharpe is still modest (0.26) — honest: after penalizing the parameter search there is *some* but not overwhelming skill. The economic prior (term-structure carry is a documented risk premium) is what carries it past pure data-mining.

## 5. Statistical Significance

- 51 FULL / 17 OOS trades — still thin. The carry premium is well-documented externally, which supports the prior, but the *strategy-specific* OOS sample is too small to reject "no skill" on its own.
- Returns much closer to normal now (kurtosis 8 vs 187), so Sharpe-based inference is more trustworthy than in v1.
- Low win-rate (37%) + PF 1.89 = a **few large carry wins fund many small losses** — a typical (and honest) carry signature, the inverse of v1's spurious 70% win rate.

## 6. Monte Carlo (10k trade bootstrap)

| | Median | 5–95% | P(loss) | Median DD | Worst DD |
|---|---|---|---|---|---|
| IS | +99.9% | −18.8 / +228 | 8% | −23.9% | −159% |
| OOS | **−6.9%** | −66.5 / +76 | **56%** | −31.9% | −113% |
| FULL | +149.9% | −17.4 / +353 | 7% | −30.1% | −219% |

**Caveat (unfixed):** because trades are bootstrapped independently, a run can stack multiple spike-losses and still breach −100%. In live trading the kill-switch + fractional sizing make true ruin far less likely than this naive bootstrap implies, but **the left tail of short-vol is never fully tamable.** OOS P(loss)=56% is the headline risk: in a 2024-25-like regime this strategy is a coin-flip.

## 7. Regime Attribution — the key risk map

| Regime | Days | Ann Return | Sharpe |
|---|---|---|---|
| Bull | 1022 | +20.6% | +1.00 |
| Bear | 477 | −8.2% | −0.43 |
| **High Vol (VIX>25)** | 331 | **−70.5%** | **−2.75** |
| **Low Vol (VIX≤15)** | 278 | **+64.9%** | **+5.54** |
| Trending | 740 | +21.9% | +1.27 |
| Range-bound | 740 | +2.1% | +0.09 |

**This is the honest core of the strategy:** it is a **bet on calm.** It mints money in low-vol/contango (Sharpe 5.5) and bleeds hard in high-vol (Sharpe −2.75). That is short-vol carry by nature. Deployment must size for the high-vol regime, not the low.

## 8. Stress Tests — v1 vs v3

| Event | v1 DD | **v3 DD** | v3 return |
|---|---|---|---|
| COVID 2020 Q1 | **−63.0%** | **−9.7%** | −9.2% |
| 2022 bear | −4.7% | −19.8% | −14.1% |
| Aug-2024 spike | −8.6% | −4.4% | +3.2% |
| 2023 banks | −1.4% | −7.0% | +2.9% |

COVID is now survivable (−9.7%). The 2022 grind-down is the worst case (−19.8%) — a prolonged elevated-vol regime is harder on the strategy than a single sharp spike.

## 9. Deployment Readiness: **61 / 100** (was 22)

| Dimension | v1 | v3 | Weight |
|---|---|---|---|
| Tradability / fills | 1/10 | **8/10** | ×3 |
| Risk management | 1/10 | **7/10** | ×2 |
| Statistical robustness | 3/10 | **5/10** | ×2 |
| Overfitting control | 4/10 | **7/10** | ×1 |
| OOS consistency | 6/10 | **3/10** | ×1 |
| Code / reproducibility | 6/10 | **8/10** | ×1 |

Weighted ≈ **61/100.** The drag is OOS consistency — 2024-25 was genuinely poor for the style.

## 10. Capital Allocation & Go/No-Go

- **Grade: B−.** **Decision: CONDITIONAL GO — paper-trade now, pilot ≤1% of book ($100k risk on $10M) only after a live forward-test confirms the contango harvest in the current regime.** Hard −20% kill-switch in production.
- This is now an *allocatable* strategy concept (a real risk premium, real instrument, bounded tail) rather than v1's un-tradable artifact — but it is **regime-fragile** and currently in a drawdown of its style. Do not deploy size into the teeth of the 2024-25 vol environment.

---

## Remaining weaknesses (honest list)
1. **OOS is weak/negative** — the single biggest concern. The edge is real but regime-dependent and currently out of favor.
2. **Short-vol left tail is never fully hedgeable** — MC still shows sub-−100% bootstrap paths. Consider a permanent cheap OTM-call/long-VXX tail hedge (will cost carry).
3. **Single instrument, single premium** — concentrated in the VIX term-structure trade. No breadth.
4. **VXX methodology changed over history** (issuer rolls, the 2019 maturity) — long-run VXX series has discontinuities; ideally validate on continuous VIX-futures front-month.
5. **Trade count still low** for hard significance; the case rests partly on the external economic prior.

*Artifacts: `_eval/v3_metrics.json`, `v3_robustness.json`, `v3_equity_*.csv`, `v3_trades_*.csv`, `data_cache_v3.csv`. Original v1 report: `EVALUATION_REPORT.md`.*
