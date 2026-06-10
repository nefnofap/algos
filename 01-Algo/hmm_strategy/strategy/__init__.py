"""Strategy — signal generation and position sizing."""

from .signals import state_directions, positions_from_posteriors
from .sizing import compute_atr, compute_position_size
from .core import HMMStrategy

__all__ = [
    "state_directions",
    "positions_from_posteriors",
    "compute_atr",
    "compute_position_size",
    "HMMStrategy",
]
