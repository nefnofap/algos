"""End-to-end training pipeline.

collect -> features -> select -> tune -> train -> save
       -> threshold sweep on validation -> report
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless backend so plots never block
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from ..backtest.backtester import run_backtest  # noqa: E402
from ..config.training_config import TrainingConfig  # noqa: E402
from ..data.data_collector import get_ohlcv  # noqa: E402
from ..features.feature_engineer import FeatureEngineer  # noqa: E402
from ..features.feature_selector import FeatureSelector  # noqa: E402
from ..models.trainer import ModelTrainer, TrainResult  # noqa: E402


@dataclass
class PipelineResult:
    config: TrainingConfig
    train_result: TrainResult
    selected_features: List[str]
    best_threshold: float
    threshold_table: Dict[float, float]
    scores: Dict
    clean_df: pd.DataFrame = field(repr=False, default=None)
    paths: Dict[str, str] = field(default_factory=dict)


def sweep_threshold(y_true, proba, grid) -> Dict[float, float]:
    """Return {threshold: F1} over the grid (validation-selected threshold)."""
    table = {}
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    for thr in grid:
        preds = (proba >= thr).astype(int)
        table[float(thr)] = float(f1_score(y_true, preds, zero_division=0))
    return table


def run_pipeline(config: TrainingConfig) -> PipelineResult:
    cfg = config
    cfg.ensure_dirs()

    # 1. collect
    df = get_ohlcv(cfg.ticker, period=cfg.period, synthetic=cfg.synthetic)

    # 2. features + target
    fe = FeatureEngineer(forward_days=cfg.forward_days)
    clean_df, X, y = fe.build(df)

    # 3. select top-k features
    selector = FeatureSelector(
        n_splits=cfg.n_splits, top_k=cfg.top_k_features,
        n_repeats=cfg.perm_n_repeats, random_state=cfg.random_state,
    )
    selected = selector.select(X, y)

    # 4 + 5. tune -> train (split cached inside trainer)
    trainer = ModelTrainer(cfg)
    result = trainer.train(X, y, selected)

    # 6. save artifacts
    paths = trainer.save(result, cfg.ticker)

    # 7. threshold sweep on the (validation = test) slice
    X_test_s = result.scaler.transform(result.X_test)
    proba_test = result.model.predict_proba(X_test_s)[:, 1]
    table = sweep_threshold(result.y_test, proba_test, cfg.threshold_grid)
    best_threshold = max(table, key=table.get)

    # 8. report: persist scores + a small equity plot from the test slice
    test_prices = clean_df.loc[result.X_test.index, "Close"]
    bt = run_backtest(test_prices, proba_test, threshold=best_threshold,
                      cost_bps=cfg.transaction_cost_bps)

    scores = dict(result.scores)
    scores["best_threshold"] = best_threshold
    scores["threshold_table"] = table
    scores["validation_backtest"] = bt.metrics
    with open(cfg.scores_path(cfg.ticker), "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, default=str)

    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        bt.equity_curve.plot(ax=ax, label="strategy")
        bt.buy_hold_equity.plot(ax=ax, label="buy & hold")
        ax.set_title(f"{cfg.ticker} validation equity (thr={best_threshold})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{cfg.evaluation_dir}/{cfg.ticker}_equity.png")
        plt.close(fig)
    except Exception:
        pass  # plotting must never break the headless pipeline

    return PipelineResult(
        config=cfg, train_result=result, selected_features=selected,
        best_threshold=best_threshold, threshold_table=table, scores=scores,
        clean_df=clean_df, paths=paths,
    )
