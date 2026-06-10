"""
StrategyAdapter — the uniform interface every strategy is wrapped in.

An adapter holds whatever rolling state its underlying strategy needs and turns
a window of recent bars (+ the current open position, if any) into a single
normalized `Intent`. The engine calls `decide()` once per new bar.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from .contracts import Bar, Intent, Position


class StrategyAdapter(ABC):
    #: human-readable strategy name
    name: str = "strategy"
    #: minimum bars required before the adapter can produce a real signal
    warmup: int = 1
    #: whether this strategy is considered safe to trade live (ML bot = False)
    tradeable: bool = True

    @abstractmethod
    def decide(self, window: list[Bar], position: Optional[Position]) -> Intent:
        """
        Return an Intent given the rolling bar window and current position.

        `window` is ordered oldest -> newest; `window[-1]` is the latest bar.
        Implementations must return Intent.hold() when not enough data or no
        signal. They must NOT raise on ordinary "no signal" conditions.
        """
        raise NotImplementedError

    def ready(self, window: list[Bar]) -> bool:
        return len(window) >= self.warmup
