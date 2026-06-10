"""Engine configuration."""

from __future__ import annotations

from dataclasses import dataclass, field

from .risk import RiskConfig


@dataclass
class EngineConfig:
    strategy: str = "orb"                 # orb | trend | hodlod | ml
    symbol: str = "XAUUSD"
    broker: str = "paper"                 # paper | ctrader
    starting_equity: float = 100_000.0
    window_size: int = 600                # rolling bars kept for the adapter
    value_per_point: float = 1.0          # account-ccy P&L per 1.0 price move/unit
    risk: RiskConfig = field(default_factory=RiskConfig)
    journal_path: str | None = None       # where to write the session journal
    # strategy-specific options passed through to the adapter
    strategy_opts: dict = field(default_factory=dict)
