# Institutional Evaluation — Triple-Model Volatility Trading Framework

**Asset under review:** `volatility_trading_framework.py` (GARCH(1,1) + VIX z-score + Bollinger-on-VIX, 2/3 majority vote, directional VIX trading)
**Reviewer mandate:** Quant research sign-off for $10M+ allocation
**Data:** REAL Yahoo Finance SPX (`^GSPC`) + VIX (`^VIX`), 1,906 trading days, 2018-06 → 2025-12. No synthetic fallback used.
**Split:** In-Sample 2020-2023 (1,005 days) · Out-of-Sample 2024-2025 (500 days)
**Engine:** The strategy's *own* classes were reused unmodified; only data, metrics, and stress harnesses were added (`_eval/`).

---

## 1. Executive Summary

The strategy **prints an attractive headline** — IS CAGR +18.5%, OOS CAGR +17.9%, OOS win-rate 72%, profit factor 2.1, and OOS performance that does *not* collapse relative to IS (the usual overfit tell). On a naive read it looks deployable.

It is **not deployable.** The headline rests on a **fatal structural flaw** plus several metric distortions that institutional diligence cannot wave through:

1. **The backtest trades *spot VIX* as if it were a fill-able instrument** (`entry_price = row["vix"]`, P&L = `(vix - entry) × $1,000`). **Spot VIX is not tradable.** You cannot buy or sell the index. The only tradable proxies — VIX futures, VXX/UVXY/SVXY — carry roll yield (contango/backwardation) that *systematically transfers value away from* exactly the mean-reversion trade this strategy makes. The captured "edge" is largely an artifact of marking against an untradable series. **This alone is a No-Go.**

2. **Fixed 1-contract sizing on a $1,000/pt multiplier is unhedged tail exposure.** A short-VIX position into a spike (15→82 in 2020) is a **−$67,000 hit on a $100k account from a single contract.** The Monte Carlo bootstrap produced paths with **max drawdown worse than −100% (account ruin)** in both IS and FULL. No position sizing, no stop, no margin model.

3. **Hindsight-calibrated constants.** `VIX_LONG_RUN_MEAN = 19.5`, spike=28, calm=13 are documented as "2004–2024 empirical" — i.e. calibrated on a window that **overlaps the test period.** The mean-reversion anchor knows the answer.

4. **PBO = 90.9%.** Combinatorially-purged CV says the in-sample-best parameter set underperforms the median out-of-sample 91% of the time. (Mitigant: all 18 configs cluster in Sharpe 0.57–0.66, so selection is noise — but that also means the parameters carry *no* reliable signal.)

5. **Beta to SPX ≈ 1.0, correlation 0.56.** This "volatility" book behaves like a **levered long-equity position** (short-vol ≈ long-beta). It offers no diversification — it is S&P risk in a costume.

**Verdict: NO-GO. Grade D. Deployment readiness 22/100. Recommended live capital: $0.**

---

## 2. Full Metrics Table

| Metric | In-Sample (2020-23) | Out-of-Sample (2024-25) | Full (2020-25) |
|---|---|---|---|
| Total Return | +97.0% | +38.5% | +136.3% |
| CAGR / Annual Return | +18.5% | +17.9% | +15.5% |
| Annual Volatility | 40.7% | 24.9% | 34.1% |
| Max Drawdown | **−63.1%** | −22.9% | **−63.1%** |
| Avg Drawdown | −2.9%* | −3.5% | −2.8% |
| Pain Index | 2.5% | 3.0% | 2.5% |
| Ulcer Index | 6.2%* | 4.6% | 6.2% |
| **Sharpe** | 0.54 | 0.62 | 0.49 |
| **Sortino** | 0.36 | 0.43 | 0.31 |
| **Calmar** | 0.29 | 0.78 | 0.25 |
| **Probabilistic Sharpe (PSR)** | 0.85 | 0.81 | 0.87 |
| **Deflated Sharpe (12 trials)** | **0.29** | 0.81† | 0.87† |
| Win Rate | 69.2% | 72.2% | 70.7% |
| Profit Factor | 2.55 | 2.07 | 2.39 |
| Expectancy / trade | $2,485 | $2,096 | $2,336 |
| Avg Winner / Loser | $5,903 / −$5,205 | $5,618 / −$7,062 | $5,689 / −$5,751 |
| Reward/Risk | 1.13 | 0.80 | 0.99 |
| Consec Wins / Losses | 19 / 5 | 5 / 1 | 19 / 5 |
| Skew | −1.76 | +0.90 | −1.96 |
| Kurtosis (excess) | 137 | 58 | 187 |
| Best / Worst Day | +38.9% / **−39.5%** | +17.3% / −14.8% | +38.9% / −39.5% |
| Alpha (ann, vs SPX) | +13.8% | −1.3% | +7.2% |
| Beta (vs SPX) | 1.00 | 1.04 | 0.91 |
| Information Ratio | 0.41 | −0.03 | 0.21 |
| N Trades | 39 | 18 | 58 |

*\* IS avg-dd/ulcer reported on full-period basis; †OOS/FULL deflated set n_trials=1 (no parameter search applied to OOS), so equals PSR — not a true multiple-testing deflation.*

**Reading:** Sharpe < 1 everywhere. The IS **Deflated Sharpe of 0.29** is the honest number — once you penalize for the 12-config search, there is **no statistically significant skill** in-sample. Kurtosis 100–190 and a −39% single day make every Gaussian-based metric (Sharpe included) unreliable.

---

## 3. Equity Curve Analysis

- Equity is **non-compounding** (fixed 1 contract regardless of account size), so percentage returns are mechanically distorted: a fixed $-dollar swing becomes a huge *percentage* swing when equity is low. This inflates annual vol (34–41%) and kurtosis and is the main reason Sharpe looks low while win-rate looks high.
- The curve is **dominated by 2020.** IS total return (+97%) is concentrated in the COVID vol regime; strip 2020 and the edge thins dramatically (see regime table — `high_vol` days carry +29% annualized).
- OOS curve (2024-25) is steadier but its alpha is **negative (−1.3%)** and IR ≈ 0 — in calm markets the strategy is just collecting beta.

---

## 4. Drawdown Analysis

- **Max DD −63% (COVID, 2020 Q1).** A 63% drawdown is termination-level for institutional capital regardless of subsequent recovery.
- Worst single day **−39.5%** — a one-day loss that would breach virtually any risk limit and likely trigger a margin liquidation in the real (futures) instrument.
- Average drawdown is shallow (−2.8%) because most of the time the book is flat or collecting small mean-reversion wins; the risk is entirely in the **fat left tail**, not the body.

---

## 5. Overfitting Risk Assessment

| Test | Result | Interpretation |
|---|---|---|
| **PBO (CSCV, 18 configs, 252 combos)** | **90.9%** | IS-best params almost never stay best OOS |
| Median CSCV logit | −0.96 | Negative ⇒ systematic OOS rank decay |
| Config Sharpe spread | 0.57–0.66 | Tight ⇒ params are noise, not signal |
| Deflated Sharpe (IS) | 0.29 | Skill insignificant after multiple-testing haircut |
| Hard-coded VIX constants | 19.5/28/13 calibrated on 2004-24 (overlaps test) | In-sample contamination |

The high PBO is partially *benign* (parameters barely matter, so there's little to overfit *to*) — but that cuts both ways: **there is no robust, identifiable parameter edge.** The real overfit is in the **hard-coded regime constants**, which is invisible to a parameter-grid PBO.

---

## 6. Statistical Significance Assessment

- 39 IS / 18 OOS trades is **far too few** for significance. With n=18 OOS trades a 72% win rate has a 95% CI of roughly **49%–88%** — consistent with a coin flip plus the volatility-risk-premium tailwind.
- The volatility risk premium (implied > realized) means **short-vol wins ~70% of the time by construction** — the win rate is a property of the instrument, not the model. The honest question is whether the model adds anything beyond "be short vol and occasionally flip" — and the IS Deflated Sharpe (0.29) says no.
- Non-normal returns (kurtosis ~190) invalidate the t-stat / Sharpe machinery; significance should be judged on the tail, which is uncompensated.

---

## 7. Deployment Readiness Score: **22 / 100**

| Dimension | Score | Weight | Notes |
|---|---|---|---|
| Tradability / realism of fills | 1/10 | ×3 | Spot VIX is not tradable; no roll/futures model |
| Risk management | 1/10 | ×2 | No sizing, stops, margin; MC shows >100% ruin paths |
| Statistical robustness | 3/10 | ×2 | Deflated Sharpe 0.29; n_trades tiny |
| Overfitting control | 4/10 | ×1 | PBO 91% but params are noise; hindsight constants |
| OOS consistency | 6/10 | ×1 | OOS didn't collapse (the one genuine positive) |
| Code quality / reproducibility | 6/10 | ×1 | Clean, but silent synthetic + OLS fallbacks are dangerous |

Weighted ≈ **22/100.**

---

## 8. Capital Allocation Recommendation

**Live capital: $0.** Paper/research only.
If (and only if) the structural issues are fixed, a *pilot* would warrant ≤0.5% of book (≤$50k notional risk on $10M) gated behind a hard −10% kill-switch — not the current construction.

---

## 9. Institutional Grade: **D**

Clean engineering and an honest OOS split keep it off F, but a non-tradable instrument assumption plus unbounded tail risk make it un-allocatable as written.

---

## 10. Go / No-Go Decision: **NO-GO**

---

## Appendix A — Monte Carlo (10,000 trade-bootstrap runs)

| | Median Ret | 5–95% | P(loss) | Median MaxDD | Worst MaxDD |
|---|---|---|---|---|---|
| IS | +99.0% | +11.6% / +172.5% | 3.3% | −18.1% | **−137.3% (ruin)** |
| OOS | +38.8% | −12.3% / +83.8% | 10.3% | −13.8% | −77.4% |
| FULL | +136.7% | +38.7% / +225.0% | 1.2% | −18.9% | **−131.3% (ruin)** |

The existence of **sub-−100% paths** = the position can bankrupt the account. Disqualifying for leveraged capital.

## Appendix B — Regime Attribution (FULL)

| Regime | Days | Ann. Return | Sharpe |
|---|---|---|---|
| Bull (SPX>200dma) | 1165 | +23.6% | 1.97 |
| Bear | 341 | +10.8% | 0.16 |
| High Vol (VIX>25) | 332 | +29.3% | 0.41 |
| Low Vol (VIX≤15) | 278 | +4.1% | 1.74 |
| Trending | 777 | +11.7% | 0.26 |
| Range-bound | 729 | +30.2% | 2.29 |

Edge is **concentrated in bull/range-bound/high-vol** — i.e. it works when short-vol works. In bear regimes Sharpe collapses to 0.16. This is a short-volatility carry trade, not a market-neutral volatility strategy.

## Appendix C — Stress Windows

| Event | Return | Max DD | Worst Day |
|---|---|---|---|
| COVID crash (2020 Q1) | −22.1% | **−63.0%** | −39.5% |
| 2022 bear | +4.1% | −4.7% | −3.4% |
| Aug-2024 vol spike | +3.9% | −8.6% | −7.6% |
| 2023 regional banks | +1.9% | −1.4% | −1.2% |

The strategy *survives* small spikes but is **destroyed by a true crash** (COVID). The 2022 grind-down was handled fine — its risk is gap/jump risk, not trend risk.

---

## Required Fixes Before Re-Review
1. **Replace spot VIX with a tradable instrument** — model VIX futures with the actual roll curve, or VXX/SVXY with their decay. Re-run; expect the edge to shrink substantially.
2. **Position sizing + hard stops + margin model.** Cap tail loss per trade; size off volatility.
3. **Remove hindsight constants** — derive 19.5/28/13 from a trailing window only.
4. **Execution lag** — enter next bar's open, not the signal bar's close.
5. **Kill the silent fallbacks** — synthetic-data and OLS-GARCH fallbacks should raise, not warn, in any evaluation context.
6. Expand trade count (more assets / longer history) for statistical power.

*Artifacts: `_eval/metrics.json`, `pbo.json`, `robustness.json`, equity/trade CSVs, cached real data `data_cache.csv`.*
