# ML Trading Bot — LightGBM Next-Week Direction Classifier

An educational, end-to-end machine-learning pipeline that trains a
[LightGBM](https://lightgbm.readthedocs.io/) gradient-boosted classifier to
predict the **next-week (5 trading days ahead) up/down direction** of a stock
or ETF from ~28 technical indicators, then backtests a simple long/flat
strategy on the prediction probabilities.

Based on the "Neural Hacks with Vasanth" tutorial — but this is the
**bug-fixed / corrected** implementation (the original framework had several
data-leakage and API bugs; see [Corrections](#corrections-vs-the-original)).

> ⚠️ **HONEST REALITY — read this first.**
> On real out-of-sample data the technical-only daily-direction edge is
> **approximately nil**:
> - **SPY** ≈ 47% accuracy / ~0.40 ROC-AUC — *worse than random*.
> - **AAPL** ≈ 0.50 ROC-AUC, profit factor ~1.40 — but still **underperforms
>   buy-and-hold**.
>
> The "81% accuracy" headline from the tutorial is **look-ahead-bias inflated**
> (indicators/labels leaking future information into the train set). Treat this
> repository as an **educational ML-engineering pipeline**, not a profitable
> trading system. **This is not investment advice.**

---

## Concept

1. **Collect** daily OHLCV bars (via `yfinance`, with a deterministic synthetic
   fallback so everything runs offline).
2. **Engineer 28 features** — momentum (RSI, MACD ×3, CCI), trend (SMA
   10/20/50/200, EMA 10/20/50), volatility (Bollinger high/low/mid/width/%b,
   ATR, rolling std), volume (Chaikin Money Flow, OBV), plus raw OHLCV and two
   derived returns.
3. **Label**: `future_price = Close.shift(-5)`; `target = (future_price > Close)`.
4. **Select** the top-k features by **permutation importance** under a
   **TimeSeriesSplit** (no shuffling — respects time order).
5. **Tune** LightGBM with **Optuna** (TPE), maximizing **F1 on a chronological
   validation slice**; `StandardScaler` is fit on train only.
6. **Train** the final model on the cached split and report Accuracy / F1 /
   **ROC-AUC**.
7. **Sweep a probability threshold** (0.40–0.55) on validation to convert
   probabilities to long/flat signals.
8. **Backtest** a vectorized long/flat strategy with transaction costs
   (default 5 bps/side), plus a **walk-forward** variant that periodically
   retrains.

## Install

```bash
pip install -r requirements.txt
# or, explicitly:
pip install lightgbm optuna ta scikit-learn pandas matplotlib yfinance pytest
```

Python 3.10+ recommended (developed/tested on 3.14).

## Usage

```bash
# Fully offline smoke run on synthetic data (fast):
python main.py --synthetic --fast --n-trials 5

# Real data for SPY (downloads via yfinance; 50 trials):
python main.py --ticker SPY --n-trials 50

# AAPL, custom horizon:
python main.py --ticker AAPL --forward-days 5 --n-trials 50
```

If `yfinance`/network is unavailable, the data collector automatically falls
back to synthetic OHLCV (a warning is emitted), so the pipeline never hard-fails.

### CLI flags
| flag | default | meaning |
|------|---------|---------|
| `--ticker` | `SPY` | instrument symbol |
| `--synthetic` | off | force synthetic OHLCV (skip network) |
| `--n-trials` | `20` | Optuna trials |
| `--forward-days` | `5` | prediction horizon (trading days) |
| `--period` | `5y` | history length |
| `--fast` | off | fewer features (top-8), fewer trials/repeats |

## Run the tests

```bash
python -m pytest tests/ -q
```

All tests use **synthetic data** and require **no network**.

## Key parameters

| param | default | notes |
|-------|---------|-------|
| `forward_days` | 5 | predict 5 trading days ahead |
| `period` | `5y` | history window |
| `random_state` | 42 | reproducibility |
| `n_splits` | 5 | TimeSeriesSplit folds |
| `top_k_features` | 12 (8 fast) | permutation-importance selection |
| `perm_n_repeats` | 10 (3 fast) | permutation_importance repeats |
| `n_trials` | 20 (50 real) | Optuna trials |
| threshold sweep | 0.40–0.55 | validation-selected long threshold |
| `transaction_cost_bps` | 5 | per side |

### Optuna search space (corrected)
`n_estimators` int(100,1000), `learning_rate` float(0.01,0.3),
`num_leaves` int(10,100), `min_child_samples` int(1,100),
`subsample` float(0.5,1.0), `colsample_bytree` float(0.5,1.0),
`reg_alpha` float(1e-8,10, log), `reg_lambda` float(1e-8,10, log),
`max_depth` int(3,12). Objective = **maximize F1** on the validation slice.

## Artifacts layout

```
artifacts/
├── models/       <TICKER>_lgbm.pkl       (pickled LGBMClassifier)
├── scalers/      <TICKER>_scaler.pkl     (pickled StandardScaler)
├── features/     <TICKER>_features.pkl   (selected feature names)
└── evaluation/   <TICKER>_scores.json    (metrics + threshold table)
                  <TICKER>_equity.png     (equity curve plot)
```

## Project layout

```
ml_trading_bot/
├── config/training_config.py     TrainingConfig dataclass + central paths
├── data/data_collector.py        get_ohlcv() yfinance + synthetic GBM fallback
├── features/
│   ├── feature_engineer.py       FeatureEngineer: 28 indicators + target
│   └── feature_selector.py       TimeSeriesSplit + permutation_importance
├── models/
│   ├── hyperparameter_tuner.py   Optuna search (corrected space, F1 objective)
│   └── trainer.py                tune->train->save facade; cached split
├── backtest/
│   ├── backtester.py             vectorized + walk-forward long/flat backtest
│   └── metrics.py                Sharpe/Sortino/Calmar/CAGR/MDD/... 
├── train/train_module.py         end-to-end pipeline + threshold sweep
├── tests/test_pipeline.py        13 synthetic-data pytest tests
├── main.py                       argparse CLI
└── artifacts/                    saved models/scalers/features/evaluation
```

## Corrections vs. the original

| original (buggy) | corrected |
|------------------|-----------|
| `ta.volume.VolumenIndicator(...)` | `ChaikinMoneyFlowIndicator(...).chaikin_money_flow()` |
| `ta.volatility.StandardDeviation(...)` | `Close.rolling(20).std()` |
| `ta.trend.CCI(...)` | `CCIIndicator(high,low,close,window=20).cci()` |
| `ATRIndicator(...)` used as object | `.average_true_range()` |
| `'max_num_leaves'` in Optuna | `'num_leaves'` (+ added `'max_depth'`) |
| `for i,(tr,te) in skf.split(...)` | `enumerate(skf.split(...))` |
| `StratifiedKFold(shuffle=True)` (leakage) | `TimeSeriesSplit` |
| `prepare_data()` called twice | split computed once & **cached** |
| no AUC | added `stratify`-aware **ROC-AUC** reporting |
| not importable | added `__init__.py` everywhere |
| no CLI | `argparse` in `main.py` |
| blocking plots | `matplotlib` **Agg** backend |

---

*Educational use only. Not investment advice.*
