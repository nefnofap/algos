"""Institutional Trend Following — SMO framework.

SMO = Structure (Volume Profile) + Momentum (Hull MA) + Order Flow (Footprint).
"""

from .schemas import (
    Tick,
    OHLCVBar,
    FootprintBar,
    VolumeProfile,
    TradeSignal,
    make_price_level,
)
from .trend_detection import hull_ma, label_trend, calculate_atr
from .footprint import (
    aggregate_ticks_to_footprint,
    detect_stacked_imbalances,
    detect_absorption,
    detect_delta_divergence,
)
from .volume_profile import (
    calculate_volume_profile,
    detect_auction_state,
    classify_structural_gaps,
)
from .risk_management import (
    calculate_stop_loss,
    update_trailing_stop,
    calculate_position_size,
)
from .signal_generation import (
    check_confluence,
    generate_entry_signal,
    check_exit_conditions,
)
from .main_algo import InstitutionalTrendAlgo

__all__ = [
    "Tick",
    "OHLCVBar",
    "FootprintBar",
    "VolumeProfile",
    "TradeSignal",
    "make_price_level",
    "hull_ma",
    "label_trend",
    "calculate_atr",
    "aggregate_ticks_to_footprint",
    "detect_stacked_imbalances",
    "detect_absorption",
    "detect_delta_divergence",
    "calculate_volume_profile",
    "detect_auction_state",
    "classify_structural_gaps",
    "calculate_stop_loss",
    "update_trailing_stop",
    "calculate_position_size",
    "check_confluence",
    "generate_entry_signal",
    "check_exit_conditions",
    "InstitutionalTrendAlgo",
]
