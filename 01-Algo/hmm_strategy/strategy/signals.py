"""Signal generation from HMM regime posteriors.

All functions are causal: they use only filtered posteriors and emission
means — no future data.
"""

from __future__ import annotations

import numpy as np

from hmm_strategy.engine.hmm import DiagGaussianHMM, Scaler


def state_expected_returns(model: DiagGaussianHMM, scaler: Scaler) -> np.ndarray:
    """Per-state expected per-bar return (raw, un-scaled) from emission mean of
    feature 0 (`returns`). No future data involved."""
    return model.means_[:, 0] * scaler.scale[0] + scaler.mean[0]


def state_directions(
    model: DiagGaussianHMM,
    scaler: Scaler,
    dead_zone_frac: float = 0.05,
) -> np.ndarray:
    """Map each state to {-1, 0, +1} by sign of its expected return, with a
    dead-zone of `dead_zone_frac` * (per-bar return std) to drop ~flat regimes."""
    exp_ret = state_expected_returns(model, scaler)
    dz = dead_zone_frac * scaler.scale[0]
    dirs = np.where(exp_ret > dz, 1, np.where(exp_ret < -dz, -1, 0))
    return dirs.astype(int)


def positions_from_posteriors(
    post: np.ndarray,
    directions: np.ndarray,
    gate: float = 0.875,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decide a position in {-1,0,+1} per bar from posteriors.

    Trade the dominant state's direction only when its posterior prob >= gate.
    Returns (positions, top_state, top_prob).
    """
    top_state = post.argmax(axis=1)
    top_prob = post.max(axis=1)
    raw_dir = directions[top_state]
    pos = np.where(top_prob >= gate, raw_dir, 0).astype(int)
    return pos, top_state, top_prob
