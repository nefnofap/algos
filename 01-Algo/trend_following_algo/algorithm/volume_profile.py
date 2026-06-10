"""Structure layer: Volume Profile, auction state, and structural gaps.

Bug fix #2: the value area (VAH/VAL) uses the canonical Steidlmayer construction.
Start at the POC and expand outward one row at a time toward the higher-volume
adjacent side until >= value_area_percentage (default 70%) of total volume is
captured. We do NOT use idxmin/idxmax on a cumulative mask.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .schemas import VolumeProfile


def calculate_volume_profile(
    prices,
    volumes,
    num_bins: int = 50,
    value_area_percentage: float = 0.70,
    lvn_threshold: float = 0.5,
    hvn_threshold: float = 1.5,
) -> VolumeProfile:
    """Build a volume profile from price/volume arrays.

    Prices are binned into ``num_bins`` rows. The POC is the highest-volume row.
    VAH/VAL come from the Steidlmayer 70% value area. LVNs are rows below
    ``lvn_threshold * mean_row_volume``; HVNs are rows above
    ``hvn_threshold * mean_row_volume``.
    """
    prices = np.asarray(prices, dtype=float)
    volumes = np.asarray(volumes, dtype=float)

    if prices.size == 0:
        return VolumeProfile(poc=0.0, vah=0.0, val=0.0)

    pmin, pmax = float(prices.min()), float(prices.max())
    if pmax <= pmin:
        # Degenerate range: single price level.
        total = float(volumes.sum())
        return VolumeProfile(
            poc=pmin,
            vah=pmin,
            val=pmin,
            total_volume=total,
            value_area_volume=total,
            price_volume_dict={pmin: total},
        )

    bins = np.linspace(pmin, pmax, num_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2.0
    # Bucket each price into a bin index.
    idx = np.clip(np.digitize(prices, bins) - 1, 0, num_bins - 1)
    row_volume = np.zeros(num_bins, dtype=float)
    np.add.at(row_volume, idx, volumes)

    total_volume = float(row_volume.sum())
    price_volume_dict = {
        float(centers[i]): float(row_volume[i])
        for i in range(num_bins)
        if row_volume[i] > 0
    }

    # POC: highest-volume row.
    poc_idx = int(np.argmax(row_volume))
    poc = float(centers[poc_idx])

    # --- Fix #2: canonical Steidlmayer value area ---
    target = value_area_percentage * total_volume
    captured = row_volume[poc_idx]
    lower = poc_idx  # inclusive
    upper = poc_idx  # inclusive
    n = num_bins
    while captured < target and (lower > 0 or upper < n - 1):
        # Volume of the next two rows below (lower side) and above (upper side).
        below_idx = lower - 1
        above_idx = upper + 1
        below_vol = row_volume[below_idx] if below_idx >= 0 else -1.0
        above_vol = row_volume[above_idx] if above_idx <= n - 1 else -1.0

        if above_vol < 0 and below_vol < 0:
            break

        # Expand toward the higher-volume adjacent side.
        if above_vol > below_vol:
            upper = above_idx
            captured += row_volume[above_idx]
        elif below_vol > above_vol:
            lower = below_idx
            captured += row_volume[below_idx]
        else:
            # Tie: prefer the side that exists; if both, expand both.
            if above_vol >= 0:
                upper = above_idx
                captured += row_volume[above_idx]
            if below_vol >= 0 and captured < target:
                lower = below_idx
                captured += row_volume[below_idx]

    val = float(centers[lower])
    vah = float(centers[upper])
    value_area_volume = float(captured)

    # LVNs / HVNs based on mean volume of *non-empty* rows.
    nonzero = row_volume[row_volume > 0]
    mean_row = float(nonzero.mean()) if nonzero.size else 0.0
    lvns: List[float] = []
    hvn: List[float] = []
    for i in range(num_bins):
        if row_volume[i] <= 0:
            continue
        if row_volume[i] < lvn_threshold * mean_row:
            lvns.append(float(centers[i]))
        elif row_volume[i] > hvn_threshold * mean_row:
            hvn.append(float(centers[i]))

    return VolumeProfile(
        poc=poc,
        vah=vah,
        val=val,
        lvns=lvns,
        hvn=hvn,
        total_volume=total_volume,
        value_area_volume=value_area_volume,
        price_volume_dict=price_volume_dict,
    )


def detect_auction_state(
    current_price: float,
    volume_profile: VolumeProfile,
    previous_poc: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify the auction state relative to the value area.

      - balance:      VAL <= price <= VAH
      - bullish_oob:  price > VAH (out of balance to the upside)
      - bearish_oob:  price < VAL (out of balance to the downside)

    ``strategy`` is 'trend_following' when out of balance, else 'fade_edges'.
    """
    price = float(current_price)
    vah = volume_profile.vah
    val = volume_profile.val
    poc = volume_profile.poc

    if price > vah:
        state = "bullish_oob"
        bias = "bullish"
        strategy = "trend_following"
    elif price < val:
        state = "bearish_oob"
        bias = "bearish"
        strategy = "trend_following"
    else:
        state = "balance"
        bias = "neutral"
        strategy = "fade_edges"

    poc_rotation = None
    if previous_poc is not None:
        if poc > previous_poc:
            poc_rotation = "up"
        elif poc < previous_poc:
            poc_rotation = "down"
        else:
            poc_rotation = "flat"

    return {
        "state": state,
        "bias": bias,
        "strategy": strategy,
        "poc_rotation": poc_rotation,
        "distance_from_poc": price - poc,
        "distance_from_vah": price - vah,
        "distance_from_val": price - val,
    }


def classify_structural_gaps(
    prev_close: float,
    curr_open: float,
    volume_profile: VolumeProfile,
    trend: int = 0,
    gap_threshold_pct: float = 0.002,
) -> Dict[str, Any]:
    """Classify a structural gap as breakaway / runaway / exhaustion / none.

      - breakaway:  gap out of the value area in the direction of a forming move.
      - runaway:    gap in the direction of an established trend (continuation).
      - exhaustion: gap counter to a strong existing trend (potential reversal).
    """
    if prev_close == 0:
        return {"gap": False, "type": "none", "size_pct": 0.0, "direction": None}

    size_pct = (curr_open - prev_close) / prev_close
    direction = "up" if size_pct > 0 else "down"

    if abs(size_pct) < gap_threshold_pct:
        return {"gap": False, "type": "none", "size_pct": size_pct, "direction": direction}

    outside_value = curr_open > volume_profile.vah or curr_open < volume_profile.val

    if trend == 0:
        gap_type = "breakaway" if outside_value else "runaway"
    elif (trend > 0 and direction == "up") or (trend < 0 and direction == "down"):
        gap_type = "runaway"
    else:
        gap_type = "exhaustion"

    return {
        "gap": True,
        "type": gap_type,
        "size_pct": size_pct,
        "direction": direction,
        "outside_value_area": outside_value,
    }
