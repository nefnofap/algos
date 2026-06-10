"""BrokerClient — the interface the engine routes orders through."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..contracts import Bar, Position, Fill, Side


class BrokerClient(ABC):
    """
    Minimal broker interface. PaperBroker simulates this locally; cTraderClient
    talks to the cTrader Open API. The engine only knows these methods.
    """

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def equity(self) -> float:
        """Current account equity in account currency."""

    @abstractmethod
    def position(self, symbol: str) -> Optional[Position]:
        """Open position for a symbol, or None."""

    @abstractmethod
    def bracket_order(self, symbol: str, side: Side, qty: float,
                      entry: Optional[float], stop: Optional[float],
                      target: Optional[float]) -> Position:
        """
        Open a position with attached stop-loss and take-profit.
        entry=None means market order at the current price.
        """

    @abstractmethod
    def close(self, symbol: str, price: Optional[float] = None,
              reason: str = "") -> Optional[Fill]:
        """Close the open position for a symbol; return the exit Fill."""

    def on_bar(self, bar: Bar) -> list[Fill]:
        """
        Notify the broker of a new bar so simulated brokers can check
        stop/target fills. Live brokers may ignore this. Returns any fills
        (e.g. a stop or target that triggered).
        """
        return []
