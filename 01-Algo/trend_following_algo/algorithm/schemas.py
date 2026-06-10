"""Data schemas for the Institutional Trend Following (SMO) framework.

SMO = Structure (Volume Profile) + Momentum (Hull MA) + Order Flow (Footprint).

Bug fixes applied here:
  - Fix #4: ``TradeSignal`` includes ``timestamp`` and ``exit_price`` fields.
  - Fix #5: Price levels are *not* a nested ``PriceLevelMetrics`` dataclass; they
    are plain dicts (see :func:`make_price_level`). ``FootprintBar.price_levels``
    is therefore a ``dict`` keyed by price -> price-level-dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Tick:
    """A single trade print."""

    timestamp: Any
    price: float
    volume: float
    aggressor: str  # 'buy' or 'sell'
    exchange: str = ""
    symbol: str = ""


@dataclass
class OHLCVBar:
    """An OHLCV bar with optional order-flow annotations."""

    timestamp: Any
    open: float
    high: float
    low: float
    close: float
    volume: float
    delta: float = 0.0
    buy_volume: float = 0.0
    sell_volume: float = 0.0


def make_price_level(
    price: float,
    buy_volume: float,
    sell_volume: float,
    imbalance_ratio: float = 3.0,
) -> Dict[str, Any]:
    """Build a price-level dict (Fix #5: un-nested, plain dict).

    Keys: price, buy_volume, sell_volume, delta, total_volume,
    imbalance_ratio, is_imbalanced.

    A level is flagged imbalanced when the dominant side's volume exceeds the
    other side's volume by at least ``imbalance_ratio`` (diagonal-style ratio on
    the same level).
    """
    delta = buy_volume - sell_volume
    total_volume = buy_volume + sell_volume

    # Determine imbalance: dominant side >= imbalance_ratio * other side.
    is_imbalanced = False
    if buy_volume > 0 and sell_volume == 0 and buy_volume > 0:
        is_imbalanced = True
    elif sell_volume > 0 and buy_volume == 0 and sell_volume > 0:
        is_imbalanced = True
    elif sell_volume > 0 and buy_volume / sell_volume >= imbalance_ratio:
        is_imbalanced = True
    elif buy_volume > 0 and sell_volume / buy_volume >= imbalance_ratio:
        is_imbalanced = True

    return {
        "price": float(price),
        "buy_volume": float(buy_volume),
        "sell_volume": float(sell_volume),
        "delta": float(delta),
        "total_volume": float(total_volume),
        "imbalance_ratio": float(imbalance_ratio),
        "is_imbalanced": bool(is_imbalanced),
    }


@dataclass
class FootprintBar:
    """A footprint bar: price -> price-level dict (Fix #5).

    ``price_levels`` is a dict keyed by price. Each value is a plain dict produced
    by :func:`make_price_level`.
    """

    timestamp: Any
    price_levels: Dict[float, Dict[str, Any]] = field(default_factory=dict)
    bar_delta: float = 0.0
    total_buy_volume: float = 0.0
    total_sell_volume: float = 0.0


@dataclass
class VolumeProfile:
    """Volume profile output."""

    poc: float
    vah: float
    val: float
    lvns: List[float] = field(default_factory=list)
    hvn: List[float] = field(default_factory=list)
    total_volume: float = 0.0
    value_area_volume: float = 0.0
    price_volume_dict: Dict[float, float] = field(default_factory=dict)


@dataclass
class TradeSignal:
    """A trade signal (Fix #4: includes timestamp and exit_price)."""

    action: str  # 'ENTER', 'HOLD', 'EXIT', 'NONE'
    direction: Optional[str] = None  # 'long' / 'short' / None
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    position_size: float = 0.0
    confidence: float = 0.0
    rationale: str = ""
    trend: int = 0
    auction_state: str = ""
    order_flow_delta: float = 0.0
    imbalances_count: int = 0
    absorption_detected: bool = False
    timestamp: Any = None
    exit_price: Optional[float] = None
