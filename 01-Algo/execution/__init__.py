"""
Execution engine for the 01-Algo strategies.

A broker-agnostic engine that wraps any strategy (via a StrategyAdapter) and
routes its normalized Intents to a broker (PaperBroker by default, cTrader Open
API for live demo trading). Sizing follows the user's standing risk rule
(0.15-0.20% per session), not the strategies' backtest 1%/trade.

Paper-trade ready. Nothing here trades real capital unless explicitly pointed at
a funded account.
"""

from .contracts import Bar, Intent, Position, Fill, Side, Action
from .strategy_adapter import StrategyAdapter

__all__ = ["Bar", "Intent", "Position", "Fill", "Side", "Action",
           "StrategyAdapter"]
