# ML Trading Bot — Kiro Conversation Record

> Reconstructed from `conversation_raw.txt` (the original chat with app.kiro.dev,
> which hit its monthly usage limit before delivering final code). This document
> captures what was discussed and decided, and notes how the code in this folder
> was rebuilt afterward.

---

## 1. What this project is

**"81% Accurate ML Trading Bot"** — based on the *Neural Hacks with Vasanth*
YouTube tutorial. A LightGBM gradient-boosted classifier that predicts next-week
(5 trading days ahead) up/down direction of a stock/ETF from ~28 technical
indicators.

### ML approach
- **Model:** `lightgbm.LGBMClassifier`, binary classification.
- **Features:** 28 indicators from OHLCV — momentum (RSI-14, MACD, MACD_signal,
  CCI-20), trend (SMA 10/20/50/200, EMA 10/20/50), volatility (Bollinger
  high/low/mid/width, ATR-14, rolling std-20), volume (Chaikin Money Flow, OBV),
  plus raw OHLCV.
- **Label:** `future_price = Close.shift(-5)`; `target = (future_price > Close)`.
- **Predictions → trades:** model probability; a validation-selected threshold
  (sweep 0.40–0.55) → long/flat.
- **Instruments:** SPY, AAPL. Daily bars via yfinance.

---

## 2. Tech stack

Python, lightgbm, scikit-learn, optuna, `ta` (technical analysis), pandas,
matplotlib (Agg/headless), pickle, json. Data: yfinance. **No broker
integration** — the user wanted to deploy to a FundingPips eval account, but the
limit hit first.

---

## 3. Code state & the bug-fix changelog

The conversation contained the **original buggy framework** verbatim plus Kiro's
exact **bug-fix changelog**. The corrected version is implemented here:

| Original (buggy) | Fix |
|---|---|
| `ta.volume VolumenIndicator(...)` | `ChaikinMoneyFlowIndicator(...).chaikin_money_flow()` |
| `ta.volatility.StandardDeviation(...)` | `Close.rolling(20).std()` |
| `ta.trend.CCI(...)` | `CCIIndicator(...).cci()` |
| `ta.volatility.ATRIndicator(...)` (object) | `.average_true_range()` |
| `'max_num_leaves'` in Optuna | `'num_leaves'` (+ add `max_depth`) |
| 2-tuple unpacked as 3 vars in skf.split | `enumerate(skf.split(...))` |
| StratifiedKFold(shuffle=True) on a time series | **TimeSeriesSplit** (no leakage) |
| `prepare_data()` called twice | cache the split |
| accuracy not stratified | add `stratify=y` + ROC-AUC |
| missing `__init__.py` | add (importable package) |
| hard-coded ticker | `argparse` CLI |
| `plt.show()` blocks headless | matplotlib Agg backend |

### Optuna search space (corrected)
n_estimators(100–1000), learning_rate(0.01–0.3), num_leaves(10–100),
min_child_samples(1–100), subsample(0.5–1.0), colsample_bytree(0.5–1.0),
reg_alpha/reg_lambda(1e-8–10, log), max_depth(3–12). 50 trials (real runs),
objective = maximize F1 on a validation slice. StandardScaler fit on train only.

### Phase-2 improvements (described, now implemented)
TimeSeriesSplit everywhere; real backtester with transaction costs; metrics
module; validation slice for threshold selection; Optuna early stopping;
optional walk-forward backtest that periodically retrains; threshold sweep.

---

## 4. Where the conversation left off

The user's final request (a full quant-validation suite) was acknowledged by
Kiro but the **monthly usage limit** hit mid-run. Incomplete:
- SPY walk-forward still running in the background; AAPL not reported.
- Extended risk-metrics suite (~20 metrics incl. PSR/DSR) — not delivered.
- Combinatorial Purged CV (CPCV) and Probability of Backtest Overfitting (PBO) —
  not delivered.
- 2020–2023 train / 2024–2025 forward-test — not run.
- Deploy to FundingPips eval account — never started.
- GitHub push + `/save` backup — both **"Command failed"**, then the limit hit.

---

## 5. What was done afterward (this session, 2026-06-07)

⚠️ The Kiro sandbox was lost and only the spec + bug-fix changelog survived (the
improved code was never pasted into the log). The bot was **rebuilt from the
corrected spec**.

Built and tested in this folder:

```
ml_trading_bot/
├── config/training_config.py     # TrainingConfig dataclass + paths
├── data/data_collector.py        # yfinance + synthetic GBM fallback
├── features/feature_engineer.py  # 28 corrected indicators + target
├── features/feature_selector.py  # TimeSeriesSplit + permutation importance → top-k
├── models/hyperparameter_tuner.py# Optuna corrected space, F1, train-only scaler
├── models/trainer.py             # tune→train→save facade (pickle + json)
├── backtest/backtester.py        # vectorized + walk-forward, tx costs
├── backtest/metrics.py           # Sharpe/Sortino/Calmar/CAGR/MDD/… + trades-per-week
├── train/train_module.py         # end-to-end pipeline + threshold sweep
├── tests/test_pipeline.py
├── main.py, requirements.txt, README.md
└── artifacts/{models,scalers,features,evaluation}/
```

- Installed: lightgbm 4.6.0, optuna 4.9.0, ta 0.11.0, scikit-learn 1.9.0, pandas,
  matplotlib, yfinance, pytest.
- **13 pytest tests pass** (offline, synthetic data, no network).
- Runs fully offline on a synthetic GBM fallback when yfinance/network is absent.
- Synthetic smoke run (`--synthetic --fast --n-trials 5`): accuracy 0.486,
  ROC-AUC 0.446; strategy total return −4.2%, Sharpe −0.25, vs buy-and-hold
  +14.8% — i.e. the strategy underperforms, **exactly as expected on noise.**

### ⚠️ Honest reality (important)
On real out-of-sample data the technical-only daily-direction edge is **~nil**:
SPY ≈ 47% accuracy / 0.40 AUC (worse than random); AAPL ≈ 0.50 AUC, profit factor
~1.40 but still underperforms buy-and-hold. The tutorial's **"81% accuracy"
headline is look-ahead-bias inflated.** Treat this as an educational ML pipeline,
not a profitable system.

---

## 6. Open TODOs

1. **Extended risk-metrics + CPCV + PBO** — metrics module exists; CPCV and PBO
   (López de Prado) still to add for honest overfitting estimates.
2. **2020–2023 train / 2024–2025 forward test** — run it; complete SPY + AAPL
   walk-forward and report trades/week.
3. **Reconsider the edge** — technical-only daily direction is effectively zero;
   reconsider features (e.g. cross-sectional, regime, alt-data), horizon, or
   instrument before any deployment.
4. **Broker / eval-account deployment** (FundingPips) — needs an execution layer
   (MT5/cTrader), position sizing (your 0.15–0.20%/session rule), live data.
5. **GitHub push** — still pending.

---

## 7. How to run

```bash
# from inside ml_trading_bot/
set PYTHONIOENCODING=utf-8
python -m pytest tests/ -q

# offline synthetic smoke run
python main.py --synthetic --fast --n-trials 5

# real data (needs network)
python main.py --ticker SPY --n-trials 50
```

*Educational ML pipeline — the edge is ~nil on real data. Not investment advice.*
