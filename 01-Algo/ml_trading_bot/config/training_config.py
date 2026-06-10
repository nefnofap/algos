"""Central configuration for the ML trading bot.

All tunable parameters and artifact paths live here so the rest of the
pipeline stays free of magic numbers and hard-coded paths.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Tuple

# Project root = the directory containing this package (ml_trading_bot/)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")


@dataclass
class TrainingConfig:
    """Single source of truth for a training/backtest run."""

    # --- data ---
    ticker: str = "SPY"
    period: str = "5y"
    synthetic: bool = False

    # --- labeling ---
    forward_days: int = 5            # predict direction 5 trading days ahead

    # --- optuna / tuning ---
    n_trials: int = 20               # small default so smoke runs finish fast
    random_state: int = 42

    # --- feature selection ---
    n_splits: int = 5                # TimeSeriesSplit splits
    top_k_features: int = 12         # top-12 features (top-8 in fast mode)
    perm_n_repeats: int = 10         # permutation_importance n_repeats

    # --- threshold sweep ---
    threshold_low: float = 0.40
    threshold_high: float = 0.55
    threshold_steps: int = 16        # inclusive grid over [low, high]

    # --- backtest ---
    transaction_cost_bps: float = 5.0   # per side
    walk_forward_retrain_every: int = 21  # steps between walk-forward retrains

    # --- speed knob ---
    fast: bool = False

    # --- artifact paths ---
    artifacts_dir: str = ARTIFACTS_DIR
    models_dir: str = field(default="", init=False)
    scalers_dir: str = field(default="", init=False)
    features_dir: str = field(default="", init=False)
    evaluation_dir: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.models_dir = os.path.join(self.artifacts_dir, "models")
        self.scalers_dir = os.path.join(self.artifacts_dir, "scalers")
        self.features_dir = os.path.join(self.artifacts_dir, "features")
        self.evaluation_dir = os.path.join(self.artifacts_dir, "evaluation")

        if self.fast:
            # fast mode: fewer features, fewer trials, fewer perm repeats
            self.top_k_features = min(self.top_k_features, 8)
            self.perm_n_repeats = min(self.perm_n_repeats, 3)

    # --- convenience ---
    @property
    def threshold_grid(self) -> List[float]:
        if self.threshold_steps <= 1:
            return [self.threshold_low]
        step = (self.threshold_high - self.threshold_low) / (self.threshold_steps - 1)
        return [round(self.threshold_low + i * step, 4) for i in range(self.threshold_steps)]

    def ensure_dirs(self) -> None:
        for d in (self.models_dir, self.scalers_dir, self.features_dir, self.evaluation_dir):
            os.makedirs(d, exist_ok=True)

    def model_path(self, ticker: str | None = None) -> str:
        t = ticker or self.ticker
        return os.path.join(self.models_dir, f"{t}_lgbm.pkl")

    def scaler_path(self, ticker: str | None = None) -> str:
        t = ticker or self.ticker
        return os.path.join(self.scalers_dir, f"{t}_scaler.pkl")

    def features_path(self, ticker: str | None = None) -> str:
        t = ticker or self.ticker
        return os.path.join(self.features_dir, f"{t}_features.pkl")

    def scores_path(self, ticker: str | None = None) -> str:
        t = ticker or self.ticker
        return os.path.join(self.evaluation_dir, f"{t}_scores.json")
