"""
Combinatorial Purged Cross-Validation (CPCV).

Reference: Lopez de Prado, "Advances in Financial Machine Learning" (2018), ch. 12.

Splits N observations into `n_groups` contiguous groups, then forms every
combination of `n_test_groups` groups as the test set (the rest is train). Train
indices adjacent to each test block are *purged* (removed if their label window
overlaps the test block) and *embargoed* (a buffer after each test block is also
removed) to prevent leakage from autocorrelated / overlapping-label data.

This yields C(n_groups, n_test_groups) splits and, because each group appears in
many test sets, many backtest paths — far more robust than a single train/test
cut. Use the splits to drive model CV or to build the performance matrix fed to
the PBO/CSCV routine.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


class CombinatorialPurgedCV:
    def __init__(self, n_groups: int = 6, n_test_groups: int = 2,
                 embargo_pct: float = 0.01):
        if n_test_groups >= n_groups:
            raise ValueError("n_test_groups must be < n_groups")
        if n_test_groups < 1 or n_groups < 2:
            raise ValueError("need n_groups >= 2 and n_test_groups >= 1")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo_pct = embargo_pct

    def n_splits(self) -> int:
        from math import comb
        return comb(self.n_groups, self.n_test_groups)

    def split(self, n_samples: int):
        """
        Yield (train_idx, test_idx) numpy arrays for each combinatorial split.

        Purging: a train sample is dropped if it falls within `embargo` steps
        *before* a test block (its forward-looking label could overlap) or
        within the embargo *after* a test block.
        """
        if n_samples < self.n_groups:
            raise ValueError("n_samples must be >= n_groups")
        idx = np.arange(n_samples)
        groups = np.array_split(idx, self.n_groups)
        embargo = int(round(n_samples * self.embargo_pct))

        for test_combo in combinations(range(self.n_groups), self.n_test_groups):
            test_idx = np.concatenate([groups[g] for g in test_combo])
            test_idx.sort()

            # Build the set of indices to exclude from training: the test blocks
            # plus an embargo buffer on both sides of every contiguous test run.
            excluded = np.zeros(n_samples, dtype=bool)
            excluded[test_idx] = True

            # Find contiguous test runs to apply symmetric embargo around them.
            runs = _contiguous_runs(test_idx)
            for start, end in runs:  # inclusive bounds
                lo = max(0, start - embargo)
                hi = min(n_samples - 1, end + embargo)
                excluded[lo:hi + 1] = True

            train_idx = idx[~excluded]
            # test_idx itself stays as the (un-embargoed) test set
            yield train_idx, test_idx


def _contiguous_runs(sorted_idx: np.ndarray):
    """Return list of (start, end) inclusive index runs from a sorted array."""
    if sorted_idx.size == 0:
        return []
    runs = []
    start = prev = int(sorted_idx[0])
    for v in sorted_idx[1:]:
        v = int(v)
        if v == prev + 1:
            prev = v
        else:
            runs.append((start, prev))
            start = prev = v
    runs.append((start, prev))
    return runs
