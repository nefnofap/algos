"""Trainer facade: tune -> train -> save, with a cached train/test split.

The split is computed ONCE and cached (the original code called
prepare_data() twice). Saves model + scaler + feature list via pickle and a
scores summary via json.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ..config.training_config import TrainingConfig
from .hyperparameter_tuner import HyperparameterTuner


@dataclass
class TrainResult:
    model: LGBMClassifier
    scaler: StandardScaler
    features: List[str]
    params: Dict
    scores: Dict
    # cached split for downstream use (backtest / threshold sweep)
    X_train: pd.DataFrame = field(repr=False, default=None)
    X_test: pd.DataFrame = field(repr=False, default=None)
    y_train: pd.Series = field(repr=False, default=None)
    y_test: pd.Series = field(repr=False, default=None)
    test_index: pd.Index = field(repr=False, default=None)


class ModelTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self._split_cache: Optional[Tuple] = None

    def prepare_data(self, X: pd.DataFrame, y: pd.Series, test_fraction: float = 0.2):
        """Chronological split, computed once then cached.

        Fixes the original bug where prepare_data() was called twice.
        """
        if self._split_cache is not None:
            return self._split_cache
        n = len(X)
        cut = int(n * (1 - test_fraction))
        cut = max(1, min(cut, n - 1))
        X_train, X_test = X.iloc[:cut], X.iloc[cut:]
        y_train, y_test = y.iloc[:cut], y.iloc[cut:]
        self._split_cache = (X_train, X_test, y_train, y_test)
        return self._split_cache

    def train(self, X: pd.DataFrame, y: pd.Series, features: List[str]) -> TrainResult:
        cfg = self.config
        X = X[features].copy()
        X_train, X_test, y_train, y_test = self.prepare_data(X, y)

        # Scaler fit on train only.
        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Tune on the training slice.
        tuner = HyperparameterTuner(n_trials=cfg.n_trials, random_state=cfg.random_state)
        params = tuner.tune(X_train_s, y_train.values)

        model = LGBMClassifier(random_state=cfg.random_state, verbose=-1, **params)
        model.fit(X_train_s, y_train)

        # --- evaluation (incl. ROC-AUC reporting) ---
        proba = model.predict_proba(X_test_s)[:, 1]
        preds = (proba >= 0.5).astype(int)
        scores = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "roc_auc": (float(roc_auc_score(y_test, proba))
                        if y_test.nunique() > 1 else float("nan")),
            "best_f1_validation": tuner.best_value_,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "features": list(features),
            "params": params,
        }

        return TrainResult(
            model=model, scaler=scaler, features=list(features), params=params,
            scores=scores, X_train=X_train, X_test=X_test,
            y_train=y_train, y_test=y_test, test_index=X_test.index,
        )

    def save(self, result: TrainResult, ticker: Optional[str] = None) -> Dict[str, str]:
        cfg = self.config
        cfg.ensure_dirs()
        t = ticker or cfg.ticker
        paths = {
            "model": cfg.model_path(t),
            "scaler": cfg.scaler_path(t),
            "features": cfg.features_path(t),
            "scores": cfg.scores_path(t),
        }
        with open(paths["model"], "wb") as f:
            pickle.dump(result.model, f)
        with open(paths["scaler"], "wb") as f:
            pickle.dump(result.scaler, f)
        with open(paths["features"], "wb") as f:
            pickle.dump(result.features, f)
        with open(paths["scores"], "w", encoding="utf-8") as f:
            json.dump(result.scores, f, indent=2, default=str)
        return paths

    @staticmethod
    def load(config: TrainingConfig, ticker: Optional[str] = None):
        t = ticker or config.ticker
        with open(config.model_path(t), "rb") as f:
            model = pickle.load(f)
        with open(config.scaler_path(t), "rb") as f:
            scaler = pickle.load(f)
        with open(config.features_path(t), "rb") as f:
            features = pickle.load(f)
        return model, scaler, features
