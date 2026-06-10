# LVN Reaction Strategy Specification

## 1) Strategy Purpose
This strategy trades reactions around validated low volume nodes (LVNs) built from a higher-timeframe volume profile anchored to confirmed swing highs and swing lows. The model waits for price to interact with the LVN, then classifies the interaction as rejection, reclaim, or failure, and enters only after confirmation.[1][2][3]

## 2) Core Market Structure
1. Detect the latest confirmed swing high and swing low on the higher timeframe.
2. Build a fixed-range volume profile between those swing points.
3. Identify LVNs and HVNs.
4. Keep only LVNs that are sandwiched between two HVNs where each HVN has at least 2x to 3x the LVN volume.
5. Use only those validated LVNs for entry decisions.[2][4][5]

## 3) Valid LVN Definition
A valid LVN is a true low-volume gap between stronger volume areas, not a random thin area. The LVN must be strong enough to act as a reaction zone where price can bounce, reclaim, or fail back through.[6][1][2]

## 4) The Three LVN Behaviors
The strategy recognizes three LVN states:
- bounce and reject,
- push through and reclaim,
- push through and fail back through.

The system should wait for the market to prove which state is active before entering.[5][7]

## 5) Long Entry Logic
### Long Setup A: Bounce long
- Price comes from above.
- Price touches the LVN.
- Price rejects.
- A 5-minute candle closes above the LVN.
- Enter long after the close confirms acceptance above the LVN.

### Long Setup B: Push-through reclaim long
- Price comes from above.
- Price pushes through the LVN.
- Price retraces slightly.
- Price reclaims and holds above the LVN.
- A 5-minute candle closes above the LVN after the reclaim.
- Enter long after confirmation.

### Long Setup C: Failure reversal long
- Price comes from below.
- Price pushes through the LVN downward.
- Price fails to hold below the LVN.
- Price returns above the LVN.
- A 5-minute candle closes above the LVN.
- Enter long after the reclaim back above the LVN.[7][8][5]

## 6) Short Entry Logic
### Short Setup A: Bounce short
- Price comes from below.
- Price touches the LVN.
- Price rejects.
- A 5-minute candle closes below the LVN.
- Enter short after the close confirms acceptance below the LVN.

### Short Setup B: Push-through reclaim short
- Price comes from below.
- Price pushes through the LVN.
- Price retraces slightly.
- Price reclaims and holds below the LVN.
- A 5-minute candle closes below the LVN after the reclaim.
- Enter short after confirmation.

### Short Setup C: Failure reversal short
- Price comes from above.
- Price pushes through the LVN upward.
- Price fails to hold above the LVN.
- Price returns below the LVN.
- A 5-minute candle closes below the LVN.
- Enter short after the reclaim back below the LVN.[8][5][7]

## 7) Entry Confirmation Rules
Only take an entry if at least one of these confirms:
- 5-minute candle close confirms the side.
- Footprint absorption confirms the move.
- Delta divergence supports rejection or reclaim.
- Higher-timeframe trend agrees with the direction.
- Session filter shows active liquidity.
- Price is not trapped in chop or low-volatility noise.[4][2][5]

## 8) Stop Loss Rule
- Place the stop at the *border of the LVN*.
- For a long, place the stop just below the lower border of the LVN.
- For a short, place the stop just above the upper border of the LVN.
- Add only a very small buffer if needed for spread or noise.
- Do not place the stop in the middle of the LVN.[9][4][6]

## 9) Target Rules
The target should be the next structural level in the trade direction:
- next LVN,
- next HVN,
- POC,
- VAH,
- VAL,
- or the next swing high/low.

Partial profit-taking can be taken at the first opposing structural node.[3][1][2]

## 10) Recommendations
Add these improvements to make the model stronger:

- Add a higher-timeframe trend filter.
- Add a session filter for liquid periods only.
- Add footprint confirmation like absorption, imbalance, or delta divergence.
- Add a minimum LVN quality rule with the 2x to 3x HVN-to-LVN ratio.
- Add candle-close confirmation so wick-only touches are ignored.
- Add an ATR buffer option for the stop.
- Add a minimum reward-to-risk filter.
- Add partial profit-taking at the first opposing node.
- Add a no-trade chop filter.
- Add a setup scoring system.
- Add separate stats by setup type.
- Add yearly and session-based performance analysis.
- Add walk-forward or combinatorial purged cross-validation.
- Add Monte Carlo testing.
- Add realistic slippage and commission modeling.[10][11][12][13]

## 11) No-Trade Conditions
Do not take the trade if:
- price only taps the LVN with no close confirmation,
- the LVN is weak and fails the volume ratio test,
- the market is in low-liquidity chop,
- the next target is too close for proper risk-reward,
- the setup conflicts strongly with the higher-timeframe trend without extra confirmation.

## 12) Backtest Window
- Backtest period: 2020-01-01 to 2023-12-31.
- Include realistic slippage and commissions.
- Prefer walk-forward analysis or combinatorial purged cross-validation.
- Evaluate results both in-sample and out-of-sample.[11][12][13][10]

## 13) Required Backtest Metrics
The backtest must report:
- Sharpe Ratio
- Sortino Ratio
- Calmar Ratio
- Deflated Sharpe Ratio
- Probabilistic Sharpe Ratio
- Win Rate
- Profit Factor
- CAGR
- Annual Volatility
- Maximum Drawdown
- Average Drawdown
- Pain Index
- Skewness
- Kurtosis
- Best Day
- Worst Day
- Beta
- Alpha
- Information Ratio
- Probability of Backtest Overfitting
- Combinatorial Purged Cross-Validation[13][10][11]

## 14) Additional Outputs
Also report:
- Expectancy.
- Average R.
- Exposure time.
- Trade duration.
- Long vs short breakdown.
- Setup-type breakdown.
- Session breakdown.
- Year-by-year performance.
- Parameter sensitivity.
- Monte Carlo robustness.

## 15) Coding Instructions
```text
Build a multi-timeframe LVN reaction strategy backtester.

Inputs:
- Higher timeframe candles
- Lower timeframe candles
- Volume profile data or reconstructed volume-by-price data
- Swing detection settings
- LVN/HVN ratio threshold
- Session filter settings
- Confirmation settings
- Risk settings

Process:
1. Detect confirmed swing highs and swing lows on the higher timeframe.
2. Build a fixed-range volume profile between those swing points.
3. Identify LVNs and HVNs.
4. Keep only LVNs where each adjacent HVN is at least 2x to 3x the LVN volume.
5. On the lower timeframe, wait for price to interact with a valid LVN.
6. Classify the interaction as one of three states:
   - bounce and reject,
   - push through and reclaim,
   - push through and fail back through.
7. For longs:
   - enter when price closes above the LVN after bounce or reclaim confirmation.
8. For shorts:
   - enter when price closes below the LVN after bounce or reclaim confirmation.
9. The opposite-side failure is the counter-direction setup.
10. Place stops at the LVN borders.
11. Set targets at the next structural node.
12. Log all trades and compute all required metrics.

Validation:
- Use 2020-2023 backtest data.
- Use CPCV or walk-forward validation.
- Report PBO and DSR.
- Report performance by year, session, and setup type.
- Include sensitivity tests for swing logic, LVN threshold, stop buffer, and target model.
```

## 16) Final Rule Summary
- Touch and reject outward = trade that rejection.
- Push through and reclaim = trade the reclaim.
- Push through and fail back = trade the failure.
- Stop goes at the LVN border.
- Enter only after the 5-minute candle confirms the side.

---

## Sources
[1] Volume Profile Trading Strategies: Key Levels & Trade Setups — trendspider.com/learning-center/volume-profile-strategies/
[2] Volume Profile Effective Trading Guide — alchemymarkets.com/education/indicators/volume-profile/
[3] Market Profile, Volume Profile, and Auction Market Theory — wemastertrade.com/au/market-profile-volume-profile-and-auction-market-theory-explained/
[4] Volume Profile Trading: Day Trading Strategies Guide [2026] — tradingsim.com/blog/advanced-day-trading-strategies-using-volume-profile
[5] EP4 | Liquidity Auction Theory: Acceptance / Rejection — youtube.com/watch?v=XelF_dtrd9M
[6] Volume Profile - Stop Loss Hunt Locator — youtube.com/watch?v=5uYsaA4xGIw
[7] The Smart Way to Trade LVN Breakouts (Volume Profile Masterclass) — youtube.com/watch?v=2k2FWViyyrE
[8] Low Volume Node Inversions - Volume Profile Trading Strategies — youtube.com/watch?v=9e6nRhXkesQ
[9] Stop-Loss Placement Using Volume Profile — luxalgo.com/blog/stop-loss-placement-using-volume-profile/
[10] The Deflated Sharpe Ratio — davidhbailey.com/dhbpapers/deflated-sharpe.pdf
[11] Backtest overfitting in the machine learning era — sciencedirect.com/science/article/abs/pii/S0950705124011110
[12] [WITH CODE] Combinatorial Purged Cross Validation for Optimization — quantbeckman.com/p/with-code-combinatorial-purged-cross
[13] The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality — papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
