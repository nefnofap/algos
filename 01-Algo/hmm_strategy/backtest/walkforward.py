"""Walk-forward backtest with causal filtered posteriors.

At each test bar the model is fit ONLY on preceding data, and inference
uses the forward (filtered) pass — no future leakage.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from hmm_strategy.config import Config
from hmm_strategy.engine.hmm import DiagGaussianHMM
from hmm_strategy.strategy.core import HMMStrategy


def walk_forward(
    features: pd.DataFrame,
    raw: pd.DataFrame,
    config: Config,
) -> dict:
    """Rolling-window refit. Returns OOS arrays aligned to features rows.

    For test bar t: model fit on the trailing `window` bars before train_end
    (train_end <= t), scaler on the same slice, causal filtered posterior from a
    forward pass over [train_start:t]. Position sizing is applied per-bar using
    ATR from the raw data.

    Returns
    -------
    dict with keys:
        positions       : np.ndarray — sized position per bar
        top_prob        : np.ndarray — max posterior prob per bar
        top_state       : np.ndarray — dominant state index per bar
        directions      : np.ndarray — per-state direction map (last fold)
        exp_returns     : np.ndarray — per-state expected return (last fold)
        aligned         : np.ndarray — sign-aligned next-bar return at gate
        aligned_ungated : np.ndarray — sign-aligned next-bar return ungated
        n_folds         : int
    """
    X = features.values.astype(float)
    T = len(X)
    r = features["returns"].values.astype(float)
    ret_next = np.empty_like(r)
    ret_next[:-1] = r[1:]
    ret_next[-1] = np.nan

    pos = np.full(T, np.nan)
    top_prob = np.full(T, np.nan)
    top_state = np.full(T, -1, dtype=int)
    sized_pos = np.full(T, np.nan)
    aligned = np.full(T, np.nan)
    aligned_ung = np.full(T, np.nan)

    strategy = HMMStrategy(config)
    warm: Optional[DiagGaussianHMM] = None
    train_end = config.min_train
    n_folds = 0

    while train_end < T:
        seg_end = min(train_end + config.refit_every, T)
        train_start = max(0, train_end - config.window)

        # --- fit on trailing window only ---
        warm = strategy.refit(X[train_start:train_end], warm=warm)
        dirs = strategy.directions

        # --- causal filtered posteriors over [train_start:seg_end] ---
        Xs_all = strategy.scaler.transform(X[train_start:seg_end])
        post = strategy.model.filtered_posteriors(Xs_all)

        from hmm_strategy.strategy.signals import positions_from_posteriors
        seg_pos, seg_state, seg_prob = positions_from_posteriors(
            post[train_end - train_start :], dirs, gate=config.confidence_gate
        )
        ug_dir = dirs[seg_state]

        # --- ATR sizing ---
        raw_slice = raw.iloc[train_start:seg_end]
        sized = strategy.size_positions(
            raw_slice, features.index[train_start:seg_end], seg_pos
        )

        for k, t in enumerate(range(train_end, seg_end)):
            pos[t] = seg_pos[k]
            top_prob[t] = seg_prob[k]
            top_state[t] = seg_state[k]
            sized_pos[t] = sized[k]
            if t + 1 < T:
                aligned[t] = seg_pos[k] * ret_next[t] if seg_pos[k] != 0 else np.nan
                aligned_ung[t] = ug_dir[k] * ret_next[t] if ug_dir[k] != 0 else np.nan

        n_folds += 1
        train_end = seg_end

    return {
        "positions": pos,
        "sized_positions": sized_pos,
        "top_prob": top_prob,
        "top_state": top_state,
        "directions": strategy.directions if strategy.directions is not None else np.array([]),
        "exp_returns": strategy.exp_returns if strategy.exp_returns is not None else np.array([]),
        "aligned": aligned,
        "aligned_ungated": aligned_ung,
        "n_folds": n_folds,
    }
