"""Order-flow layer: footprint analysis.

Provides:
  - aggregate_ticks_to_footprint: ticks -> FootprintBar (price levels are plain
    dicts, Fix #5).
  - detect_stacked_imbalances: runs of >= min_levels consecutive imbalanced
    levels.
  - detect_absorption: high-volume / low-delta absorption zones.
  - detect_delta_divergence: buyer/seller exhaustion across bars.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .schemas import FootprintBar, make_price_level


def aggregate_ticks_to_footprint(
    ticks: List[Any],
    tick_size: float = 0.25,
    imbalance_ratio: float = 3.0,
    timestamp: Any = None,
) -> FootprintBar:
    """Aggregate a list of ticks into a FootprintBar.

    Ticks may be ``Tick`` dataclasses or dicts with ``price``, ``volume`` and
    ``aggressor`` ('buy'/'sell'). Prices are bucketed to ``tick_size``.
    """
    buckets: Dict[float, Dict[str, float]] = {}

    def _get(t: Any, key: str) -> Any:
        return getattr(t, key) if hasattr(t, key) else t[key]

    for t in ticks:
        price = float(_get(t, "price"))
        volume = float(_get(t, "volume"))
        aggressor = str(_get(t, "aggressor")).lower()
        level_price = round(round(price / tick_size) * tick_size, 10)
        b = buckets.setdefault(level_price, {"buy": 0.0, "sell": 0.0})
        if aggressor == "buy":
            b["buy"] += volume
        else:
            b["sell"] += volume

    price_levels: Dict[float, Dict[str, Any]] = {}
    total_buy = 0.0
    total_sell = 0.0
    for lvl_price, vols in buckets.items():
        pl = make_price_level(lvl_price, vols["buy"], vols["sell"], imbalance_ratio)
        price_levels[lvl_price] = pl
        total_buy += vols["buy"]
        total_sell += vols["sell"]

    if timestamp is None and ticks:
        first = ticks[0]
        timestamp = getattr(first, "timestamp", None) if hasattr(first, "timestamp") else first.get("timestamp")

    return FootprintBar(
        timestamp=timestamp,
        price_levels=price_levels,
        bar_delta=total_buy - total_sell,
        total_buy_volume=total_buy,
        total_sell_volume=total_sell,
    )


def _sorted_levels(footprint_bar: FootprintBar) -> List[Dict[str, Any]]:
    """Return price-level dicts sorted by price ascending."""
    return [footprint_bar.price_levels[p] for p in sorted(footprint_bar.price_levels.keys())]


def detect_stacked_imbalances(
    footprint_bar: FootprintBar, min_levels: int = 3
) -> Dict[str, Any]:
    """Find runs of >= ``min_levels`` consecutive imbalanced price levels.

    Returns dict(count, bullish_stacked, bearish_stacked, imbalances) where
    ``count`` is the number of qualifying stacked runs, and ``imbalances`` is a
    list of run descriptors.
    """
    levels = _sorted_levels(footprint_bar)
    runs: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []

    for lvl in levels:
        if lvl["is_imbalanced"]:
            current.append(lvl)
        else:
            if len(current) >= min_levels:
                runs.append(current)
            current = []
    if len(current) >= min_levels:
        runs.append(current)

    imbalances = []
    bullish_stacked = False
    bearish_stacked = False
    for run in runs:
        # Direction: dominant delta sign across the run.
        run_delta = sum(l["delta"] for l in run)
        direction = "bullish" if run_delta > 0 else "bearish"
        if direction == "bullish":
            bullish_stacked = True
        else:
            bearish_stacked = True
        imbalances.append(
            {
                "direction": direction,
                "levels": len(run),
                "low_price": run[0]["price"],
                "high_price": run[-1]["price"],
                "delta": run_delta,
            }
        )

    return {
        "count": len(runs),
        "bullish_stacked": bullish_stacked,
        "bearish_stacked": bearish_stacked,
        "imbalances": imbalances,
    }


def detect_absorption(
    footprint_bar: FootprintBar, volume_threshold: float = 2.0
) -> Dict[str, Any]:
    """Detect absorption zones.

    A level is an absorption zone when its total_volume exceeds the bar's average
    level volume by ``volume_threshold`` AND abs(delta) < total_volume * 0.1
    (lots of two-sided volume, little net directional progress).

    buying_absorption  when delta < 0 (sellers hit into hidden buyers).
    selling_absorption when delta >= 0 (buyers lift into hidden sellers).
    """
    levels = _sorted_levels(footprint_bar)
    if not levels:
        return {"detected": False, "zones": [], "absorption_detected": False}

    avg_volume = float(np.mean([l["total_volume"] for l in levels]))
    zones = []
    for lvl in levels:
        if (
            avg_volume > 0
            and lvl["total_volume"] > avg_volume * volume_threshold
            and abs(lvl["delta"]) < lvl["total_volume"] * 0.1
        ):
            zone_type = "buying_absorption" if lvl["delta"] < 0 else "selling_absorption"
            zones.append(
                {
                    "price": lvl["price"],
                    "type": zone_type,
                    "total_volume": lvl["total_volume"],
                    "delta": lvl["delta"],
                }
            )

    return {
        "detected": len(zones) > 0,
        "absorption_detected": len(zones) > 0,
        "zones": zones,
    }


def detect_delta_divergence(bars: List[Any]) -> Dict[str, Any]:
    """Detect delta divergence (exhaustion) over a sequence of bars.

    Each bar may be an OHLCVBar/FootprintBar-like object or dict with ``close``
    (or ``price``) and ``delta`` (or ``bar_delta``).

    buyer_exhaustion: price makes a higher high but cumulative/last delta falls.
    seller_exhaustion: price makes a lower low but delta rises.
    Confidence fixed at 0.7 when flagged.
    """
    if len(bars) < 2:
        return {"divergence": False, "type": None, "confidence": 0.0}

    def _close(b: Any) -> float:
        for k in ("close", "price"):
            if hasattr(b, k):
                return float(getattr(b, k))
            if isinstance(b, dict) and k in b:
                return float(b[k])
        return 0.0

    def _delta(b: Any) -> float:
        for k in ("delta", "bar_delta"):
            if hasattr(b, k):
                return float(getattr(b, k))
            if isinstance(b, dict) and k in b:
                return float(b[k])
        return 0.0

    prev, curr = bars[-2], bars[-1]
    pc, cc = _close(prev), _close(curr)
    pd_, cd = _delta(prev), _delta(curr)

    if cc > pc and cd < pd_:
        return {"divergence": True, "type": "buyer_exhaustion", "confidence": 0.7}
    if cc < pc and cd > pd_:
        return {"divergence": True, "type": "seller_exhaustion", "confidence": 0.7}
    return {"divergence": False, "type": None, "confidence": 0.0}
