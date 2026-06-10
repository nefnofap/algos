"""Feature selection via permutation importance under a TimeSeriesSplit.

Uses TimeSeriesSplit (NOT StratifiedKFold(shuffle=True)) to respect the
temporal ordering of the data and avoid look-ahead leakage.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


class FeatureSelector:
    """Rank features by permutation importance, return the top-k names."""

    def __init__(self, n_splits: int = 5, top_k: int = 12,
                 n_repeats: int = 10, random_state: int = 42):
        self.n_splits = n_splits
        self.top_k = top_k
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.importances_: pd.Series | None = None

    def select(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        feature_names = list(X.columns)
        # Cap splits so tiny synthetic frames still work.
        n_splits = max(2, min(self.n_splits, len(X) - 1))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        agg = np.zeros(len(feature_names), dtype=float)
        n_folds = 0
        for train_idx, test_idx in tscv.split(X):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

            # Skip degenerate folds with a single class in train.
            if y_tr.nunique() < 2:
                continue

            scaler = StandardScaler().fit(X_tr)
            X_tr_s = scaler.transform(X_tr)
            X_te_s = scaler.transform(X_te)

            model = LGBMClassifier(
                n_estimators=200, random_state=self.random_state, verbose=-1
            )
            model.fit(X_tr_s, y_tr)

            result = permutation_importance(
                model, X_te_s, y_te,
                n_repeats=self.n_repeats,
                random_state=self.random_state,
                scoring="roc_auc" if y_te.nunique() > 1 else "accuracy",
            )
            agg += result.importances_mean
            n_folds += 1

        if n_folds == 0:
            # Fallback: no usable fold -> keep first top_k features.
            self.importances_ = pd.Series(0.0, index=feature_names)
            return feature_names[: self.top_k]

        agg /= n_folds
        self.importances_ = pd.Series(agg, index=feature_names).sort_values(ascending=False)
        k = min(self.top_k, len(feature_names))
        return list(self.importances_.head(k).index)
