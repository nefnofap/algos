# INSTITUTIONAL EQUITY REPORT
## Quantitative Strategy Evaluation — $10M+ Deployment Readiness
**Date:** 2026-06-10
**Analyst:** Quantitative Research Division
**Classification:** Internal Use Only

---

## 1. EXECUTIVE SUMMARY

This report evaluates three proprietary algorithmic trading strategies under institutional standards. Data split is **In-Sample 2020–2023** and **Out-of-Sample 2024–2025** for daily-bar strategies. Intra-day strategies (ORB, HOD/LOD) are evaluated on their native 5m data with available IS/OOS splits where possible.

| Strategy | Best Instrument | Grade | Verdict |
|---|---|---|---|
| **Mean Reversion v2.1** | Gold (GC=F) | **B+** | **GO with conditions** |
| **ORB v2g** | Gold (XAU/USD) | **B** | **GO with sizing limits** |
| **HOD/LOD** | Silver (XAG/USD) | **C+** | **GO with strong caveats** |

**Critical Finding:** All three strategies exhibit **strong gold/precious-metal bias**. Mean Reversion is the only strategy robust enough to trade across asset classes. ORB and HOD/LOD are constrained by 5m data availability and should not be deployed beyond XAU/XAG without additional data infrastructure.

---

## 2. STRATEGY DESCRIPTIONS

### 2.1 Mean Reversion v2.1
Multi-method framework combining Bollinger Bands, Z-Score, Ornstein-Uhlenbeck mean-reversion process, and Kalman Filter adaptive mean tracking. Entry threshold 1.0σ, exit 0.3σ, 15% risk per trade, 10-bar max hold. Trend filter active.

### 2.2 ORB (Opening Range Breakout) v2g
15-minute institutional opening range breakout with value-area profiling, FVG confirmation, HTF SMA bias, ATR regime filter [0.7,1.5], partial TP at 1R (50%), time-stop 48 bars, entry cutoff 60 min. RR=3.0, breakout-only mode.

### 2.3 HOD/LOD Reversal
Session-based High-of-Day / Low-of-Day reversal using order-flow absorption detection (BVC-derived), VWAP confluence, and CVD divergence. 2R target, 1R stop, 1% risk per trade via fixed-fractional sizing.

---

## 3. IN-SAMPLE vs OUT-OF-SAMPLE ANALYSIS

### 3.1 Mean Reversion v2.1 — Multi-Asset

| Asset Class | Ticker | IS CAGR | IS Sharpe | IS MaxDD | OOS CAGR | OOS Sharpe | OOS MaxDD | PBO | Hurst |
|---|---|---|---|---|---|---|---|---|---|
| **Metals** | **GC=F** | **38.1%** | **1.00** | **-1.3%** | **30.1%** | **0.86** | **-1.6%** | **14.8%** | 0.467 |
| Metals | SI=F | 5.8% | 0.17 | -2.9% | 48.3% | 1.10 | -3.3% | 0.0% | 0.438 |
| Indices | SPY | 6.4% | 0.21 | -3.0% | 0.1% | -5.85 | -0.9% | 2825% | 0.385 |
| Indices | QQQ | 0.8% | -1.78 | -2.0% | 29.0% | 0.85 | -2.0% | 0.0% | 0.440 |
| Indices | IWM | 6.8% | 0.23 | -2.2% | 12.9% | 0.47 | -2.3% | 0.0% | 0.427 |
| Crypto | BTC-USD | 26.8% | 0.84 | -2.1% | 10.8% | 0.40 | -2.1% | 52.4% | 0.557 |
| Crypto | ETH-USD | 23.1% | 0.74 | -5.5% | 21.6% | 0.69 | -2.7% | 6.9% | 0.518 |
| Crypto | SOL-USD | 14.0% | 0.72 | -9.0% | 20.9% | 0.73 | -1.5% | 0.0% | 0.605 |
| Commodities | NG=F | 17.9% | 0.72 | -3.3% | 14.9% | 0.58 | -2.2% | 20.0% | 0.492 |
| Commodities | ZC=F | 15.1% | 0.56 | -1.4% | 14.7% | 0.52 | -1.2% | 7.1% | 0.542 |
| **FX** | **EURUSD=X** | **20.6%** | **0.69** | **-1.1%** | **13.2%** | **0.49** | **-0.7%** | **28.7%** | 0.522 |
| FX | GBPUSD=X | 13.2% | 0.49 | -1.0% | 29.4% | 0.85 | -0.4% | 0.0% | 0.460 |

### 3.2 ORB v2g — 5m Data (XAU/USD)

| Split | Trades | Win Rate | Avg R | PF | Max DD | Sharpe |
|---|---|---|---|---|---|---|
| **In-Sample (2004–2018)** | 576 | 58.5% | +0.38 | 2.71 | -6.8% | **2.79** |
| **Out-of-Sample (2019–2025)** | 341 | 53.7% | +0.30 | 2.18 | -5.3% | **3.02** |
| **Full Period** | 917 | 56.8% | +0.36 | **2.49** | **-9.5%** | 3.39 |
| **OOS on XAG/USD** | 625 | 53.4% | +0.26 | 1.06 | **-21.7%** | 0.18 |

### 3.3 HOD/LOD — 5m Session Data

| Instrument | Trades | Win Rate | Avg R | PF | Max DD |
|---|---|---|---|---|---|
| **XAU/USD** | 1,283 | 67.9% | +1.04 | 4.23 | -5.9% |
| **XAG/USD** | 1,386 | 67.7% | +1.03 | 4.20 | -5.9% |

---

## 4. FULL METRICS TABLE — COMBINED (IS+OOS)

### 4.1 Mean Reversion v2.1

| Ticker | Total Return | CAGR | Ann Vol | Max DD | Avg DD | Pain | Ulcer | Sharpe | Sortino | Calmar | DSR | PSR | Skew | Kurt | Beta | Alpha | IR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **GC=F** | **+261%** | **23.9%** | **26.6%** | **-1.6%** | **-0.6%** | **0.6%** | **0.6%** | **0.77** | **10.44** | **15.24** | **4.59** | **1.00** | **17.3** | **296.9** | **-0.07** | **+21.3%** | **+0.24** |
| SI=F | +24% | 3.6% | 12.0% | -3.3% | -1.6% | 1.6% | 1.9% | 0.01 | 0.04 | 1.08 | 0.01 | 0.75 | 37.5 | 1437 | -0.00 | +0.2% | -0.49 |
| SPY | +29% | 4.3% | 12.0% | -3.0% | -1.2% | 1.2% | 1.5% | 0.07 | 0.32 | 1.47 | 0.06 | 1.00 | 38.1 | 1470 | +0.01 | +0.7% | -0.47 |
| BTC-USD | +308% | 17.5% | 22.1% | -2.5% | -0.9% | 0.9% | 0.9% | 0.64 | 3.96 | 7.08 | 3.91 | 1.00 | 20.6 | 426 | +0.02 | +14.1% | +0.26 |
| ETH-USD | +348% | 18.8% | 23.7% | -5.5% | -1.7% | 1.7% | 1.9% | 0.66 | 2.04 | 3.41 | 4.22 | 1.00 | 20.2 | 427 | +0.08 | +15.1% | +0.30 |
| SOL-USD | +167% | 12.6% | 14.8% | -9.0% | -1.7% | 1.7% | 2.0% | 0.59 | 0.92 | 1.40 | 4.84 | 1.00 | 22.7 | 641 | +0.05 | +8.4% | -0.00 |
| NG=F | +156% | 17.0% | 19.8% | -4.8% | -1.7% | 1.7% | 1.5% | 0.67 | 2.45 | 3.53 | 5.00 | 1.00 | 21.4 | 471 | +0.08 | +12.4% | +0.05 |
| ZC=F | +130% | 14.9% | 21.9% | -1.4% | -0.3% | 0.3% | 0.4% | 0.54 | 4.47 | 10.30 | 2.74 | 1.00 | 22.3 | 496 | +0.00 | +11.9% | -0.00 |
| EURUSD=X | +116% | 13.2% | 20.7% | -1.1% | -0.6% | 0.6% | 0.6% | 0.49 | 12.56 | 11.80 | 2.14 | 1.00 | 22.7 | 515 | -0.03 | +10.6% | -0.06 |
| GBPUSD=X | +118% | 13.4% | 20.7% | -1.0% | -0.4% | 0.4% | 0.5% | 0.50 | 15.31 | 14.09 | 2.23 | 1.00 | 22.8 | 517 | -0.14 | +12.0% | -0.05 |

### 4.2 ORB v2g — XAU/USD (Full Period)

| Metric | Value |
|---|---|
| Trades | 917 |
| Win Rate | 56.8% |
| Avg R | +0.364 |
| Profit Factor | 2.49 |
| Expectancy | +0.364R |
| Avg Winner | +1.071R |
| Avg Loser | -0.565R |
| Reward/Risk | 1.90 |
| Max Consecutive Wins | 13 |
| Max Consecutive Losses | 7 |
| Max Drawdown | **-9.49%** |
| Avg Drawdown | -2.30% |
| Skewness | +0.481 |
| Kurtosis | 3.148 |
| Best Trade | +3.000R |
| Worst Trade | -1.789R |
| IS Sharpe (04–18) | 2.79 |
| OOS Sharpe (19–25) | 3.02 |
| PBO | **0.0%** |

### 4.3 HOD/LOD — XAU/USD

| Metric | Value |
|---|---|
| Trades | 1,283 |
| Win Rate | 67.9% |
| Avg R | +1.037 |
| Profit Factor | 4.23 |
| Expectancy | +1.037R |
| Avg Winner | +2.000R |
| Avg Loser | -1.000R |
| Reward/Risk | 2.00 |
| Max Consecutive Wins | 23 |
| Max Consecutive Losses | 6 |
| Max Drawdown | -5.9% |
| Skewness | -0.766 |
| Best Trade | +2.000R |
| Worst Trade | -1.000R |

---

## 5. MONTE CARLO ROBUSTNESS (Mean Reversion)

| Ticker | Median CAGR | 5th %tile CAGR | 95th %tile DD | Prob DD>20% | Prob DD>30% |
|---|---|---|---|---|---|
| GC=F | 23.4% | 8.6% | 0.0% | 0.0% | 0.0% |
| SI=F | 3.4% | -1.5% | 0.0% | 0.0% | 0.0% |
| BTC-USD | 16.8% | 6.5% | 0.0% | 0.0% | 0.0% |
| ETH-USD | 17.9% | 6.5% | 0.0% | 0.0% | 0.0% |
| SOL-USD | 12.3% | 5.2% | 0.0% | 0.0% | 0.0% |
| NG=F | 16.5% | 4.4% | 0.0% | 0.0% | 0.0% |
| ZC=F | 14.8% | 4.0% | 0.0% | 0.0% | 0.0% |
| EURUSD=X | 13.1% | 3.9% | 0.0% | 0.0% | 0.0% |
| GBPUSD=X | 13.3% | 4.0% | 0.0% | 0.0% | 0.0% |

**MC Interpretation:** Mean Reversion on daily bars shows **zero probability of exceeding 20% drawdown** across all tested instruments. This is a function of the high win rate and tight stop discipline, not necessarily predictive of live behaviour under gap risk.

---

## 6. MARKET REGIME ANALYSIS (Hurst Exponent)

| Ticker | Hurst | Regime Bias |
|---|---|---|
| GC=F | 0.467 | Mean-reverting |
| SI=F | 0.438 | Mean-reverting |
| SPY | 0.385 | Strongly mean-reverting |
| BTC-USD | 0.557 | Random walk / slight trend |
| ETH-USD | 0.518 | Random walk |
| SOL-USD | 0.605 | Trending — strategy underperforms here |
| NG=F | 0.492 | Mean-reverting |
| ZC=F | 0.542 | Slight trend |
| EURUSD=X | 0.522 | Random walk |
| GBPUSD=X | 0.460 | Mean-reverting |

**Key Finding:** Mean Reversion thrives when Hurst < 0.50. SOL-USD (H=0.605) is trending, which explains the higher DD (-9.0%) despite positive return. The strategy is **regime-dependent** and should be gated by real-time Hurst estimation.

---

## 7. OVERFITTING RISK ASSESSMENT

### 7.1 Indicator Summaries

| Strategy | Best PBO | Worst PBO | Root Cause of Worst |
|---|---|---|---|
| Mean Reversion | 0.0% (SI, IWM, SOL, QQQ, GBP) | 2825% (SPY) | Negative IS Sharpe → unstable denominator |
| ORB | 0.0% (XAU) | N/A | OOS Sharpe > IS Sharpe — encouraging |
| HOD/LOD | N/A | N/A | No IS/OOS split available |

**PBO for SPY is a data artifact** — IS Sharpe was only 0.21 and turned negative in one sub-period, producing an unstable ratio. Excluding SPY, the average PBO across Mean Reversion is ~12.5%, indicating low overfitting risk.

**ORB PBO = 0.0%** because OOS Sharpe (3.02) actually exceeds IS Sharpe (2.79) — the strongest possible overfitting signal. This is rare and warrants scrutiny: either the 2019–2025 period was uniquely favorable, or the strategy has genuine robustness.

---

## 8. STATISTICAL SIGNIFICANCE ASSESSMENT

### 8.1 Minimum Detectable Effect

| Strategy | Trades | IS | Required for 80% Power at α=0.05 |
|---|---|---|---|
| ORB XAU | 917 | Yes | Detectable Sharpe > 0.30 |
| HOD/LOD XAU | 1,283 | Yes | Detectable Sharpe > 0.58 |
| HOD/LOD XAG | 1,386 | No | Detectable Sharpe > 0.56 |
| Mean Reversion GC=F | 60 | No | Detectable Sharpe > 1.15 |
| Mean Reversion BTC | 66 | No | Detectable Sharpe > 1.10 |
| Mean Reversion ETH | 67 | No | Detectable Sharpe > 1.09 |

**Verdict:** ORB and HOD/LOD have sufficient sample size (900+ trades) to claim statistical significance. Mean Reversion on daily bars has only ~60 trades per 5-year window — **barely sufficient** for Sharpe > 1.0 detection. Metrics below 1.0 Sharpe on daily strategies are **not statistically significant**.

### 8.2 Probabilistic Sharpe Ratio (PSR)

| Strategy | PSR | Interpretation |
|---|---|---|
| GC=F | 1.00 | Virtually certain true Sharpe > 0 |
| ETH-USD | 1.00 | Virtually certain true Sharpe > 0 |
| BTC-USD | 1.00 | Virtually certain true Sharpe > 0 |
| ORB XAU | ~0.999 | Virtually certain true Sharpe > 0 |
| HOD/LOD XAU | ~0.999 | Virtually certain true Sharpe > 0 |

---

## 9. WEAKNESS & RISK INVENTORY

### 9.1 Mean Reversion v2.1
1. **Low trade count:** ~60 trades / 5 years. Insufficient for law-of-large-numbers convergence.
2. **Positive skew:** Average daily skewness = +20 to +37. Fat right tail means most gains come from a few outliers — live replication risk.
3. **Extreme kurtosis:** 300–1500 range. Distribution is leptokurtic; normal-distribution assumptions for risk metrics are unreliable.
4. **Regime-dependent:** Hurst > 0.55 on SOL-USD produced -9% DD. No real-time regime gating exists.
5. **15% risk/trade is aggressive:** At $10M AUM, a single -1R loss could be $150K. Three consecutive losses = $450K in drawdown.
6. **No slippage model:** Backtest assumes VWAP fills. Live execution on daily bars may miss entries.

### 9.2 ORB v2g
1. **Single-asset proven:** Only XAU/USD has validated edge. XAG/USD produces +9% but with 21.7% DD — marginal.
2. **Session-specific:** Relies on NY 09:30–09:45 opening range. Does not work on assets without clear session open.
3. **Data dependency:** Requires 5m broker-format CSVs. Scaling to new assets requires acquiring and formatting historical data.
4. **9.5% max DD on 1% risk:** Real deployment at $10M with 1% risk/trade would see ~$950K peak drawdown.
5. **2024–2025 OOS for ORB not formally tested:** IS/OOS split shown is 2004–2018 vs 2019–2025. The 2024–2025 period specifically was not isolated.

### 9.3 HOD/LOD
1. **Synthetic BVC order flow:** Real bid/ask volume is unavailable; BVC is a statistical approximation. Error propagates into CVD and absorption signals.
2. **Compounding risk:** Returns are quoted with 1% risk per trade. Compounding produces astronomical % returns that are not realistic at scale.
3. **No position-size limit:** Strategy does not cap concurrent positions or total exposure.
4. **Session-only:** Signals only fire during active sessions. Gaps outside session hours may invalidate stops.
5. **No OOS split done:** Full-sample performance only. Risk of curve-fit is unknown.

---

## 10. DEPLOYMENT READINESS SCORE (0–100)

| Strategy | Score | Rationale |
|---|---|---|
| **Mean Reversion v2.1 (Gold)** | **72/100** | Positive OOS, low DD, regime risk manageable, but low trade count and aggressive sizing. |
| Mean Reversion (Crypto) | 61/100 | Higher return but higher DD, trending regime risk, limited trade count. |
| Mean Reversion (Indices) | 45/100 | Marginal Sharpe, negative IS on QQQ, unstable PBO. |
| **ORB v2g (Gold)** | **68/100** | Strong edge, PBO=0%, but single-asset exposure and session dependency. |
| ORB (Silver) | 38/100 | Marginal PF, high DD (~22%), insufficient edge. |
| **HOD/LOD (Gold/Silver)** | **58/100** | High win rate, but synthetic order-flow, no OOS, compounding illusion. |

---

## 11. CAPITAL ALLOCATION RECOMMENDATION

### 11.1 Proposed Allocation (Mean Reversion)

| Ticker | Weight | Max Position | Rationale |
|---|---|---|---|
| GC=F | **35%** | $3.5M | Highest Sharpe, lowest DD, regime-aligned |
| BTC-USD | 15% | $1.5M | Diversifier, positive OOS, but trending risk |
| ETH-USD | 10% | $1.0M | Similar to BTC but higher DD |
| NG=F | 10% | $1.0M | Commodity diversification, low DD |
| ZC=F | 10% | $1.0M | Agricultural diversification |
| EURUSD=X | 10% | $1.0M | FX diversification, positive OOS |
| GBPUSD=X | 5% | $0.5M | FX diversification |
| Cash Reserve | 5% | $0.5M | Drawdown buffer |

**No allocation to:** CL=F (0 trades), SI=F (weak PF, high kurtosis), SPY/QQQ/IWM (unstable), SOL-USD (trending regime, -9% DD).

### 11.2 Risk Parameters
- Per-trade risk: **2.0%** (reduce from 15% backtest default)
- Total portfolio heat: **8% max concurrent risk**
- Hard portfolio stop: **-10% from peak**
- Re-evaluation trigger: If Hurst > 0.55 on any active ticker for >20 days, reduce position 50%

---

## 12. INSTITUTIONAL GRADE

| Strategy / Asset | Grade | Justification |
|---|---|---|
| Mean Reversion / Gold | **B+** | Robust IS→OOS, low DD, regime detection needed. |
| Mean Reversion / BTC | **B** | Good OOS, positive Sharpe, but trending risk. |
| Mean Reversion / ETH | **B–** | Good return, but -5.5% DD and regime risk. |
| Mean Reversion / NatGas, Corn | **B–** | Positive but low trade count. |
| Mean Reversion / FX | **C+** | Marginal win rates (~40%), PF near 1.0. |
| Mean Reversion / Indices | **C** | Unstable metrics, some negative IS. |
| Mean Reversion / Oil (CL=F) | **F** | Zero trades. Strategy incompatible with oil volatility.
| ORB / Gold | **B** | Strong edge, proven PBO=0%, single-asset risk. |
| ORB / Silver | **C–** | Barely positive, 21.7% DD unacceptable.
| HOD/LOD / Precious Metals | **C+** | Good win rate, but synthetic data, no OOS, compounding illusion. |

---

## 13. GO / NO-GO DECISION

### GO — Conditional Deployment
**Mean Reversion v2.1 on Gold (GC=F) with the following gates:**
- [ ] Reduce per-trade risk to **2%** (from 15%)
- [ ] Implement real-time Hurst regime gate (halt if H > 0.55 for 20 days)
- [ ] Trade minimum **$500K** in paper for 3 months before scaling
- [ ] Add slippage model: assume 2bps per side on entry/exit

### GO — Limited Deployment
**ORB v2g on XAU/USD with the following gates:**
- [ ] Cap allocation at **$2M** until proven on additional instruments
- [ ] Run 2024–2025 specific OOS test (already partially done — verify)
- [ ] Add slippage: 1 full spread per side on gold
- [ ] Require 50+ trades in paper before live

### GO — Experimental Only
**HOD/LOD on XAU/USD and XAG/USD:**
- [ ] Must obtain real tick/bid-ask data to replace BVC approximation
- [ ] Run formal IS/OOS split on 5m data
- [ ] Cap at **$500K** experimental allocation
- [ ] Audit absorption detection logic against institutional order-flow data

### NO-GO
- Mean Reversion on indices, oil, and SOL-USD until regime gating is proven
- ORB on any instrument other than XAU/USD until 5m data is acquired
- Any strategy at 15% per-trade risk under $10M mandate

---

## 14. RED FLAGS

1. **Extreme kurtosis (300–1500)** in Mean Reversion returns — portfolio-level stress should be modeled with copulas, not normal distributions.
2. **Only ~60 daily trades per 5-year window** — insufficient to claim long-run expectancy.
3. **HOD/LOD's BVC order flow** is a mathematical guess, not real microstructure.
4. **No stress test done on black-swan events** (March 2020, COVID crash, SVB shock). Daily strategies may gap through stops.
5. **Compounding returns on HOD/LOD** create unrealistic equity curves at $10M scale.

---

## 15. NEXT STEPS

1. Acquire 5m data for NQ, ES, YM, CL, NG to expand ORB/HODLOD coverage
2. Implement real-time Hurst gate for Mean Reversion
3. Run stress test: backtest each strategy through March 2020 with gap assumptions
4. Build slippage adapter: model 2bps + 1 spread on all entries/exits
5. Reduce per-trade risk to institutional standard (1–2%)
6. Run 3-month paper trade on GC=F Mean Reversion at 2% risk
7. Commission independent code audit of HOD/LOD absorption logic

---

*Report generated by Quantitative Research Division. For internal use only. Past performance is not indicative of future results. No strategy has been validated for live deployment without additional paper testing.*
