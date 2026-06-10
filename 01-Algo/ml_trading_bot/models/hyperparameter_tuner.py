"""Optuna hyperparameter search for the LightGBM classifier.

Corrected search space from the bug-fix changelog:
  - uses 'num_leaves' (NOT 'max_num_leaves') and adds 'max_depth'
  - StandardScaler is fit on the training slice only (no leakage)
  - objective = maximize F1 on a held-out validation slice
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)


class HyperparameterTuner:
    """Optuna TPE search returning the best LightGBM params dict."""

    def __init__(self, n_trials: int = 20, random_state: int = 42, val_fraction: float = 0.2):
        self.n_trials = n_trials
        self.random_state = random_state
        self.val_fraction = val_fraction
        self.best_params_: Dict | None = None
        self.best_value_: float | None = None

    def _split(self, X, y):
        """Chronological train/validation split (no shuffle: time series)."""
        n = len(X)
        cut = int(n * (1 - self.val_fraction))
        cut = max(1, min(cut, n - 1))
        return (X[:cut], X[cut:], y[:cut], y[cut:])

    def tune(self, X, y) -> Dict:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        X_tr, X_val, y_tr, y_val = self._split(X, y)

        # Scaler fit on train only.
        scaler = StandardScaler().fit(X_tr)
        X_tr_s = scaler.transform(X_tr)
        X_val_s = scaler.transform(X_val)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "num_leaves": trial.suggest_int("num_leaves", 10, 100),
                "min_child_samples": trial.suggest_int("min_child_samples", 1, 100),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
            }
            model = LGBMClassifier(
                random_state=self.random_state, verbose=-1, **params
            )
            model.fit(X_tr_s, y_tr)
            preds = model.predict(X_val_s)
            return f1_score(y_val, preds, zero_division=0)

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        self.best_params_ = dict(study.best_params)
        self.best_value_ = float(study.best_value)
        return self.best_params_
