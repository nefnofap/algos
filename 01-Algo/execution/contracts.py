"""
Normalized data model shared by the execution engine.

Every strategy adapter converts its native output into an `Intent`. The engine
and brokers only ever speak in these types — they never import strategy-specific
classes. This is the spine that lets four very different strategies share one
execution path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

Side = Literal["long", "short"]
Action = Literal["ENTER", "EXIT", "HOLD"]


@dataclass
class Bar:
    """One OHLCV bar for a symbol."""
    ts: datetime
    o: float
    h: float
    l: float
    c: float
    v: float
    symbol: str = ""


@dataclass
class Intent:
    """
    What a strategy WANTS to do, evaluated on the latest bar.

    `entry=None` means "enter at market". `stop`/`target` are absolute prices.
    The engine + risk layer decide whether to act and how big.
    """
    action: Action
    side: Optional[Side] = None
    entry: Optional[float] = None
    stop: Optional[float] = None
    target: Optional[float] = None
    confidence: float = 1.0
    meta: dict = field(default_factory=dict)

    @classmethod
    def hold(cls, **meta) -> "Intent":
        return cls(action="HOLD", meta=meta)

    @classmethod
    def exit(cls, **meta) -> "Intent":
        return cls(action="EXIT", meta=meta)

    @property
    def risk_per_unit(self) -> Optional[float]:
        """Absolute price distance from entry to stop, if both known."""
        if self.entry is None or self.stop is None:
            return None
        d = abs(self.entry - self.stop)
        return d if d > 0 else None


@dataclass
class Position:
    """An open position as tracked by a broker."""
    symbol: str
    side: Side
    qty: float
    entry: float
    stop: Optional[float] = None
    target: Optional[float] = None
    opened_ts: Optional[datetime] = None
    meta: dict = field(default_factory=dict)


@dataclass
class Fill:
    """A realized execution event."""
    ts: datetime
    symbol: str
    side: Side
    qty: float
    price: float
    kind: Literal["entry", "exit", "partial"] = "entry"
    reason: str = ""
    pnl: float = 0.0
