"""
In-sample / out-of-sample split helpers.

The canonical setup the four strategy projects all asked for: in-sample
2020-2023, out-of-sample 2024-2025. These helpers split either a plain return
array (by fraction) or a list of (timestamp, value) pairs (by date).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np


def is_oos_split(returns, is_fraction: float = 0.7):
    """
    Split a return array chronologically into (in_sample, out_of_sample).

    is_fraction of the observations (the earlier ones) go to in-sample.
    """
    r = np.asarray(returns, dtype=float).ravel()
    if not 0.0 < is_fraction < 1.0:
        raise ValueError("is_fraction must be in (0, 1)")
    cut = int(round(r.size * is_fraction))
    return r[:cut], r[cut:]


def is_oos_split_by_date(timestamps, values, boundary):
    """
    Split (timestamps, values) at a date boundary.

    Parameters
    ----------
    timestamps : sequence of datetime (or ISO strings).
    values : sequence of returns aligned with timestamps.
    boundary : datetime or ISO string. Observations strictly before -> IS,
        on/after -> OOS.

    Returns (is_values, oos_values) as numpy arrays.
    """
    if isinstance(boundary, str):
        boundary = datetime.fromisoformat(boundary)
    ts = [datetime.fromisoformat(t) if isinstance(t, str) else t
          for t in timestamps]
    vals = np.asarray(values, dtype=float).ravel()
    if len(ts) != vals.size:
        raise ValueError("timestamps and values must be the same length")
    is_mask = np.array([t < boundary for t in ts])
    return vals[is_mask], vals[~is_mask]
