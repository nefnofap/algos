"""Pytest suite — all tests run on SYNTHETIC data, no network required."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make the package importable when pytest is run from inside the folder.
_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from ml_trading_bot.backtest.backtester import run_backtest, walk_forward_backtest
from ml_trading_bot.backtest.metrics import METRIC_KEYS, compute_metrics, max_drawdown
from ml_trading_bot.config.training_config import TrainingConfig
from ml_trading_bot.data.data_collector import generate_synthetic_ohlcv, get_ohlcv
from ml_trading_bot.features.feature_engineer import (
    FEATURE_COLUMNS,
    FeatureEngineer,
)
from ml_trading_bot.features.feature_selector import FeatureSelector
from ml_trading_bot.models.hyperparameter_tuner import HyperparameterTuner
from ml_trading_bot.models.trainer import ModelTrainer
from ml_trading_bot.train.train_module import run_pipeline, sweep_threshold


@pytest.fixture(scope="module")
def ohlcv():
    return generate_synthetic_ohlcv(period="3y", seed=7)


@pytest.fixture(scope="module")
def built(ohlcv):
    fe = FeatureEngineer(forward_days=5)
    clean_df, X, y = fe.build(ohlcv)
    return clean_df, X, y


# 1 -----------------------------------------------------------------
def test_synthetic_data_shape(ohlcv):
    assert set(["Open", "High", "Low", "Close", "Volume"]).issubset(ohlcv.columns)
    assert len(ohlcv) > 300
    assert (ohlcv["High"] >= ohlcv["Low"]).all()
    assert (ohlcv["Close"] > 0).all()


# 2 -----------------------------------------------------------------
def test_feature_engineer_columns_and_no_nan(built):
    clean_df, X, y = built
    assert len(FEATURE_COLUMNS) == 28
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any()  # no NaN after dropna
    assert len(X) == len(y)
    assert len(X) > 100


# 3 -----------------------------------------------------------------
def test_target_is_binary(built):
    _, _, y = built
    assert set(y.unique()).issubset({0, 1})
    assert y.nunique() == 2  # both classes present


# 4 -----------------------------------------------------------------
def test_feature_selector_returns_k_names(built):
    _, X, y = built
    sel = FeatureSelector(n_splits=3, top_k=8, n_repeats=2, random_state=42)
    feats = sel.select(X, y)
    assert len(feats) == 8
    assert all(f in FEATURE_COLUMNS for f in feats)
    assert len(set(feats)) == 8  # unique


# 5 -----------------------------------------------------------------
def test_tuner_returns_params_dict(built):
    _, X, y = built
    tuner = HyperparameterTuner(n_trials=4, random_state=42)
    params = tuner.tune(X.values, y.values)
    assert isinstance(params, dict)
    for key in ("n_estimators", "learning_rate", "num_leaves", "max_depth"):
        assert key in params
    assert "max_num_leaves" not in params  # corrected name
    assert 3 <= params["max_depth"] <= 12


# 6 -----------------------------------------------------------------
def test_trainer_trains_saves_loads(tmp_path, built):
    clean_df, X, y = built
    cfg = TrainingConfig(ticker="SYN", n_trials=3, fast=True)
    cfg.artifacts_dir = str(tmp_path)
    cfg.__post_init__()
    trainer = ModelTrainer(cfg)
    feats = FEATURE_COLUMNS[:8]
    result = trainer.train(X, y, feats)
    paths = trainer.save(result, "SYN")
    for p in paths.values():
        assert os.path.exists(p)
    model, scaler, loaded_feats = ModelTrainer.load(cfg, "SYN")
    assert loaded_feats == feats
    # loaded model can predict
    pred = model.predict(scaler.transform(result.X_test))
    assert len(pred) == len(result.X_test)


# 7 -----------------------------------------------------------------
def test_split_is_cached(built):
    _, X, y = built
    cfg = TrainingConfig(ticker="SYN", n_trials=2, fast=True)
    trainer = ModelTrainer(cfg)
    s1 = trainer.prepare_data(X[FEATURE_COLUMNS[:8]], y)
    s2 = trainer.prepare_data(X[FEATURE_COLUMNS[:8]], y)
    assert s1 is s2  # same cached object, not recomputed


# 8 -----------------------------------------------------------------
def test_backtester_equity_and_metrics(built):
    clean_df, X, y = built
    rng = np.random.default_rng(0)
    proba = rng.uniform(0, 1, len(clean_df))
    prices = clean_df["Close"]
    bt = run_backtest(prices, proba, threshold=0.5, cost_bps=5.0)
    assert isinstance(bt.equity_curve, pd.Series)
    assert len(bt.equity_curve) == len(prices)
    assert bt.equity_curve.iloc[0] > 0
    for k in METRIC_KEYS:
        assert k in bt.metrics


# 9 -----------------------------------------------------------------
def test_metrics_math_sanity():
    # constant positive returns -> sharpe undefined (zero vol) -> 0, mdd == 0
    const = pd.Series([0.001] * 100)
    m = compute_metrics(const)
    assert m["max_drawdown"] == 0.0  # monotonically rising equity
    assert m["sharpe"] == 0.0        # zero volatility guard

    # a drawdown series must have max_dd <= 0
    rets = pd.Series([0.05, -0.10, 0.02, -0.03, 0.01])
    eq = (1 + rets).cumprod()
    assert max_drawdown(eq) <= 0.0

    # profit factor of all-gains is inf; win rate in [0,1]
    assert 0.0 <= m["win_rate"] <= 1.0


# 10 ----------------------------------------------------------------
def test_threshold_sweep_in_range(built):
    _, X, y = built
    cfg = TrainingConfig(n_trials=2, fast=True)
    rng = np.random.default_rng(1)
    proba = rng.uniform(0, 1, len(y))
    table = sweep_threshold(y.values, proba, cfg.threshold_grid)
    best = max(table, key=table.get)
    assert cfg.threshold_low <= best <= cfg.threshold_high
    assert all(cfg.threshold_low <= t <= cfg.threshold_high for t in table)


# 11 ----------------------------------------------------------------
def test_walk_forward_backtest(built):
    clean_df, X, y = built
    prices = clean_df["Close"]
    bt = walk_forward_backtest(
        X, y, prices, features=FEATURE_COLUMNS[:8],
        threshold=0.5, retrain_every=40, initial_train=int(len(X) * 0.6),
    )
    assert len(bt.equity_curve) > 0
    assert "sharpe" in bt.metrics
    assert bt.metrics["max_drawdown"] <= 0.0


# 12 ----------------------------------------------------------------
def test_full_pipeline_smoke(tmp_path):
    cfg = TrainingConfig(ticker="SYN", synthetic=True, period="3y",
                         n_trials=3, fast=True)
    cfg.artifacts_dir = str(tmp_path)
    cfg.__post_init__()
    pr = run_pipeline(cfg)
    assert len(pr.selected_features) == cfg.top_k_features == 8
    assert cfg.threshold_low <= pr.best_threshold <= cfg.threshold_high
    assert "accuracy" in pr.scores and "roc_auc" in pr.scores
    assert os.path.exists(cfg.model_path("SYN"))
    assert os.path.exists(cfg.scores_path("SYN"))


# 13 ----------------------------------------------------------------
def test_get_ohlcv_synthetic_offline():
    df = get_ohlcv("SPY", period="2y", synthetic=True)
    assert not df.empty
    assert set(["Open", "High", "Low", "Close", "Volume"]).issubset(df.columns)
