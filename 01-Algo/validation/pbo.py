"""
Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric
Cross-Validation (CSCV).

Reference: Bailey, Borwein, Lopez de Prado & Zhu, "The Probability of Backtest
Overfitting" (2014).

Idea: you tried N strategy configurations and picked the best on the full
sample. Is that choice likely to be overfit? Split the timeline into S equal
blocks, take every way of choosing S/2 blocks as the in-sample (IS) set (the
combinatorially symmetric partitions), and for each:
  1. pick the config that ranks best IS,
  2. find that config's rank out-of-sample (OOS) on the complementary blocks,
  3. map its OOS rank to a logit.
PBO = fraction of partitions where the IS-best config lands in the bottom half
OOS (logit < 0). High PBO (e.g. > 0.5) => the selection process is overfit.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np


def _rank_logit(oos_rank: float, n_configs: int) -> float:
    """Map an OOS rank (1=worst..n=best) to a relative rank in (0,1), then logit."""
    omega = oos_rank / (n_configs + 1.0)        # in (0,1)
    omega = min(max(omega, 1e-9), 1.0 - 1e-9)
    return math.log(omega / (1.0 - omega))


def probability_of_backtest_overfitting(
    perf_matrix,
    n_splits: int = 16,
    metric: str = "sharpe",
) -> dict:
    """
    Compute PBO from a performance matrix.

    Parameters
    ----------
    perf_matrix : array of shape (T, N) — T time observations (e.g. per-bar or
        per-trade returns) for each of N candidate configurations. Columns are
        configs, rows are aligned time steps.
    n_splits : S, the number of equal time blocks (must be even). The number of
        symmetric partitions is C(S, S/2).
    metric : "sharpe" (default) or "mean" — the IS/OOS performance score per
        config per block-set.

    Returns
    -------
    dict with:
        pbo : probability of backtest overfitting in [0, 1]
        logits : list of per-partition OOS logits of the IS-best config
        n_partitions : number of CSCV partitions evaluated
        median_oos_rank : median OOS rank (1..N) of the IS-best config
    """
    M = np.asarray(perf_matrix, dtype=float)
    if M.ndim != 2:
        raise ValueError("perf_matrix must be 2-D (T observations x N configs)")
    T, N = M.shape
    if N < 2:
        raise ValueError("need at least 2 configurations to assess overfitting")
    if n_splits % 2 != 0:
        raise ValueError("n_splits must be even")
    if n_splits > T:
        n_splits = max(2, (T // 1) - (T % 2))  # clamp; keep even
        if n_splits % 2:
            n_splits -= 1
    if n_splits < 2:
        raise ValueError("not enough observations for the requested splits")

    # Partition rows into S contiguous blocks of (near) equal size.
    block_idx = np.array_split(np.arange(T), n_splits)
    S = n_splits

    def score(rows: np.ndarray) -> np.ndarray:
        sub = M[rows, :]
        if metric == "mean":
            return sub.mean(axis=0)
        # per-period Sharpe (annualization is irrelevant for ranking)
        mu = sub.mean(axis=0)
        sd = sub.std(axis=0, ddof=1)
        sd = np.where(sd < 1e-12, np.nan, sd)
        sr = mu / sd
        return np.nan_to_num(sr, nan=-np.inf)

    logits: list[float] = []
    oos_ranks: list[int] = []
    half = S // 2
    for is_blocks in combinations(range(S), half):
        is_set = set(is_blocks)
        is_rows = np.concatenate([block_idx[b] for b in range(S) if b in is_set])
        oos_rows = np.concatenate([block_idx[b] for b in range(S) if b not in is_set])

        is_score = score(is_rows)
        oos_score = score(oos_rows)

        best_is = int(np.argmax(is_score))
        # OOS rank of the IS-best config: 1 = worst, N = best
        order = np.argsort(oos_score)            # ascending
        rank_of = np.empty(N, dtype=int)
        rank_of[order] = np.arange(1, N + 1)
        r = int(rank_of[best_is])
        oos_ranks.append(r)
        logits.append(_rank_logit(r, N))

    logits_arr = np.array(logits)
    pbo = float(np.mean(logits_arr < 0.0)) if logits_arr.size else 0.0
    return {
        "pbo": pbo,
        "logits": logits,
        "n_partitions": len(logits),
        "median_oos_rank": float(np.median(oos_ranks)) if oos_ranks else 0.0,
        "n_configs": N,
    }


def pbo_from_returns_matrix(returns_by_config: dict, n_splits: int = 16,
                            metric: str = "sharpe") -> dict:
    """
    Convenience wrapper: takes {config_name: return_array} (all equal length)
    and returns the PBO dict plus the config ordering used.
    """
    names = list(returns_by_config.keys())
    cols = [np.asarray(returns_by_config[k], dtype=float).ravel() for k in names]
    lengths = {len(c) for c in cols}
    if len(lengths) != 1:
        raise ValueError(f"all configs must have equal length; got {lengths}")
    M = np.column_stack(cols)
    out = probability_of_backtest_overfitting(M, n_splits=n_splits, metric=metric)
    out["config_names"] = names
    return out
