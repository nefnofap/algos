"""
PaperBroker — a local simulator implementing BrokerClient.

Holds one position per symbol, fills market entries at the latest bar close, and
on each subsequent bar checks whether the stop or target was touched (stop has
priority — conservative). Tracks realized P&L and equity. No network, no
credentials — this is the default broker and makes the whole engine testable.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from ..contracts import Bar, Position, Fill, Side
from .base import BrokerClient


class PaperBroker(BrokerClient):
    def __init__(self, starting_equity: float = 100_000.0,
                 value_per_point: float = 1.0):
        self.start_equity = starting_equity
        self._equity = starting_equity
        self.value_per_point = value_per_point
        self._positions: dict[str, Position] = {}
        self._last_bar: dict[str, Bar] = {}
        self.fills: list[Fill] = []

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def equity(self) -> float:
        return self._equity

    def position(self, symbol: str) -> Optional[Position]:
        return self._positions.get(symbol)

    def bracket_order(self, symbol: str, side: Side, qty: float,
                      entry: Optional[float], stop: Optional[float],
                      target: Optional[float]) -> Position:
        bar = self._last_bar.get(symbol)
        fill_px = entry if entry is not None else (bar.c if bar else entry)
        if fill_px is None:
            raise ValueError("no price available to fill market order")
        ts = bar.ts if bar else datetime.now()
        pos = Position(symbol=symbol, side=side, qty=qty, entry=fill_px,
                       stop=stop, target=target, opened_ts=ts)
        self._positions[symbol] = pos
        self.fills.append(Fill(ts=ts, symbol=symbol, side=side, qty=qty,
                               price=fill_px, kind="entry"))
        return pos

    def _pnl(self, pos: Position, exit_px: float) -> float:
        diff = exit_px - pos.entry
        if pos.side == "short":
            diff = -diff
        return diff * pos.qty * self.value_per_point

    def close(self, symbol: str, price: Optional[float] = None,
              reason: str = "") -> Optional[Fill]:
        pos = self._positions.get(symbol)
        if pos is None:
            return None
        bar = self._last_bar.get(symbol)
        exit_px = price if price is not None else (bar.c if bar else pos.entry)
        ts = bar.ts if bar else datetime.now()
        pnl = self._pnl(pos, exit_px)
        self._equity += pnl
        exit_side: Side = "short" if pos.side == "long" else "long"
        fill = Fill(ts=ts, symbol=symbol, side=exit_side, qty=pos.qty,
                    price=exit_px, kind="exit", reason=reason, pnl=pnl)
        self.fills.append(fill)
        del self._positions[symbol]
        return fill

    def on_bar(self, bar: Bar) -> list[Fill]:
        """Record the bar; trigger stop/target if the open position touched one."""
        self._last_bar[bar.symbol] = bar
        pos = self._positions.get(bar.symbol)
        if pos is None:
            return []

        hit_stop = hit_target = False
        if pos.side == "long":
            if pos.stop is not None and bar.l <= pos.stop:
                hit_stop = True
            if pos.target is not None and bar.h >= pos.target:
                hit_target = True
        else:  # short
            if pos.stop is not None and bar.h >= pos.stop:
                hit_stop = True
            if pos.target is not None and bar.l <= pos.target:
                hit_target = True

        # Stop has priority when both are touched in the same bar (conservative).
        if hit_stop:
            f = self.close(bar.symbol, price=pos.stop, reason="stop")
            return [f] if f else []
        if hit_target:
            f = self.close(bar.symbol, price=pos.target, reason="target")
            return [f] if f else []
        return []
