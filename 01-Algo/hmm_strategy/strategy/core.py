"""HMMStrategy — ties feature engineering, HMM fit, filtered posteriors,
signal generation, and ATR-based position sizing into one callable object.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from hmm_strategy.config import Config
from hmm_strategy.engine.data import load_prices
from hmm_strategy.engine.features import build_features
from hmm_strategy.engine.hmm import DiagGaussianHMM, Scaler
from hmm_strategy.strategy.signals import state_directions, positions_from_posteriors
from hmm_strategy.strategy.sizing import compute_atr, compute_position_size


class HMMStrategy:
    """Causal HMM regime strategy.

    Parameters
    ----------
    config : Config
        All hyperparameters (ticker, gate, risk, ATR multiplier, etc.).
    """

    def __init__(self, config: Config) -> None:
        self.cfg = config
        self.model: Optional[DiagGaussianHMM] = None
        self.scaler: Optional[Scaler] = None
        self.directions: Optional[np.ndarray] = None
        self.exp_returns: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    def load_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load raw OHLCV and build stationary features.

        Returns (raw_ohlcv, features) aligned so that features.index
        is a subset of raw_ohlcv.index.
        """
        raw = load_prices(
            ticker=self.cfg.ticker,
            period=self.cfg.period,
            interval=self.cfg.interval,
        )
        feats = build_features(raw)
        return raw, feats

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    def fit(self, feats: np.ndarray) -> DiagGaussianHMM:
        """Fit HMM on the provided feature matrix (causal: train only).

        Returns the fitted model; also stores scaler internally.
        """
        scaler = Scaler.fit(feats)
        Xs = scaler.transform(feats)
        model = DiagGaussianHMM(
            n_states=self.cfg.n_states,
            n_iter=self.cfg.n_iter_fit,
            tol=self.cfg.tol,
            reg_covar=self.cfg.reg_covar,
            seed=self.cfg.init_seed,
        ).fit(Xs)
        self.model = model
        self.scaler = scaler
        self.directions = state_directions(model, scaler, dead_zone_frac=self.cfg.dead_zone_frac)
        self.exp_returns = state_expected_returns(model, scaler)
        return model

    def refit(self, feats: np.ndarray, warm: Optional[DiagGaussianHMM] = None) -> DiagGaussianHMM:
        """Refit with optional warm-start (for walk-forward)."""
        scaler = Scaler.fit(feats)
        Xs = scaler.transform(feats)
        n_iter = self.cfg.n_iter_fit if warm is None else self.cfg.n_iter_warm
        model = DiagGaussianHMM(
            n_states=self.cfg.n_states,
            n_iter=n_iter,
            tol=self.cfg.tol,
            reg_covar=self.cfg.reg_covar,
            seed=self.cfg.init_seed,
        ).fit(Xs, warm_start=warm)
        self.model = model
        self.scaler = scaler
        self.directions = state_directions(model, scaler, dead_zone_frac=self.cfg.dead_zone_frac)
        self.exp_returns = state_expected_returns(model, scaler)
        return model

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def filtered_signals(self, feats: np.ndarray) -> dict:
        """Causal filtered-posterior signal generation.

        Returns dict with keys:
            positions    : np.ndarray[int]  — sized directions per bar
            top_state    : np.ndarray[int]  — dominant state index
            top_prob     : np.ndarray       — posterior of dominant state
            directions   : np.ndarray[int]  — per-state direction map
            exp_returns  : np.ndarray       — per-state expected return
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model not fitted. Call fit() or refit() first.")
        Xs = self.scaler.transform(feats)
        post = self.model.filtered_posteriors(Xs)
        pos, top_state, top_prob = positions_from_posteriors(
            post, self.directions, gate=self.cfg.confidence_gate
        )
        return {
            "positions": pos,
            "top_state": top_state,
            "top_prob": top_prob,
            "directions": self.directions,
            "exp_returns": self.exp_returns,
            "posteriors": post,
        }

    # ------------------------------------------------------------------
    # Sizing
    # ------------------------------------------------------------------
    def size_positions(
        self,
        raw: pd.DataFrame,
        feats_index: pd.DatetimeIndex,
        positions: np.ndarray,
    ) -> np.ndarray:
        """Apply ATR-based position sizing to the raw +/-1 signals.

        Computes ATR on the raw OHLCV and multiplies each signal by the
        risk-derived position size. Returns an array of sized positions
        (can be fractional, zero when ATR is missing).
        """
        atr = compute_atr(raw, period=self.cfg.atr_period)
        # Align ATR to feature rows
        atr_aligned = atr.reindex(feats_index).values
        close_aligned = raw["Close"].reindex(feats_index).values
        sizes = compute_position_size(
            close=close_aligned,
            atr=atr_aligned,
            risk_pct=self.cfg.risk_pct_per_session,
            atr_multiplier=self.cfg.atr_multiplier,
        )
        return positions * sizes


# Convenience alias kept at module level for hmm_strategy.strategy.signals import
def state_expected_returns(model: DiagGaussianHMM, scaler: Scaler) -> np.ndarray:
    """Per-state expected per-bar return (raw, un-scaled)."""
    return model.means_[:, 0] * scaler.scale[0] + scaler.mean[0]
