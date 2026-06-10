"""Risk management: stops, trailing stops, position sizing (verbatim v1)."""

from __future__ import annotations


def calculate_stop_loss(
    entry_price: float,
    atr: float,
    direction: str,
    atr_multiplier: float = 1.5,
    fallback_pct: float = 0.004,
) -> float:
    """ATR-based stop with a minimum-distance fallback floor.

    For longs the stop is the *further* (lower) of the ATR stop and the fallback
    floor — i.e. never tighter than ``fallback_pct`` below entry. For shorts,
    symmetric on the upside.
    """
    if direction == "long":
        sl = entry_price - atr * atr_multiplier
        return max(sl, entry_price * (1 - fallback_pct))
    else:
        sl = entry_price + atr * atr_multiplier
        return min(sl, entry_price * (1 + fallback_pct))


def update_trailing_stop(
    current_stop: float,
    current_price: float,
    entry_price: float,
    atr: float,
    direction: str,
    trail_threshold_pct: float = 0.01,
    trail_multiplier: float = 1.0,
) -> float:
    """Ratchet a trailing stop once price has moved ``trail_threshold_pct`` in
    favor. The stop only ever tightens (max for long, min for short)."""
    if direction == "long" and (current_price - entry_price) / entry_price >= trail_threshold_pct:
        return max(current_stop, current_price - atr * trail_multiplier)
    if direction == "short" and (entry_price - current_price) / entry_price >= trail_threshold_pct:
        return min(current_stop, current_price + atr * trail_multiplier)
    return current_stop


def calculate_position_size(
    account_balance: float,
    risk_per_trade_pct: float,
    entry_price: float,
    stop_loss: float,
    contract_multiplier: float = 1.0,
) -> int:
    """Risk-based position size, clamped to [1, 10] contracts."""
    risk_amount = account_balance * risk_per_trade_pct
    risk_per_unit = abs(entry_price - stop_loss)
    if risk_per_unit == 0:
        return 0
    return max(1, min(10, int((risk_amount / risk_per_unit) / contract_multiplier)))
