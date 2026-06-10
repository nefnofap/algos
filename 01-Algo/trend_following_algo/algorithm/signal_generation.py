"""Signal generation: confluence scoring, entry signals, exit conditions.

Bug fix #3: ``check_exit_conditions`` reads ``auction_state`` (correct spelling),
not ``audit_state``.

Confluence scoring (out of 100):
  - Trend (30):     full 30 if the Hull trend agrees with the order-flow signal;
                    15 if a trend exists but order-flow is weak/disagreeing.
  - Auction (30):   30 if out of balance (oob); 10 if in balance.
  - Location (20):  20 if price is within 0.5% of VAH / VAL / an LVN.
  - OrderFlow (20): 20 if stacked imbalances >= 3; 10 if >= 1.

confidence = score / 100; tradeable when confidence >= min_confidence and
trend != 0.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .risk_management import calculate_position_size, calculate_stop_loss
from .schemas import TradeSignal, VolumeProfile

MAX_SCORE = 100.0


def check_confluence(
    trend: int,
    auction_state: Dict[str, Any],
    order_flow: Dict[str, Any],
    volume_profile: VolumeProfile,
    current_price: float,
    min_confidence: float = 0.70,
) -> Dict[str, Any]:
    """Score the four SMO layers and decide tradeability."""
    score = 0.0
    rationale_parts = []

    of_signal = order_flow.get("signal", "neutral")  # 'bullish'/'bearish'/'neutral'
    stacked = int(order_flow.get("stacked_imbalances", 0))

    # --- Trend (30) ---
    trend_agrees = (trend > 0 and of_signal == "bullish") or (
        trend < 0 and of_signal == "bearish"
    )
    if trend != 0 and trend_agrees:
        score += 30
        rationale_parts.append("trend+flow aligned (30)")
    elif trend != 0:
        score += 15
        rationale_parts.append("trend present, weak flow (15)")

    # --- Auction (30) ---
    state = auction_state.get("state", "balance")
    if state in ("bullish_oob", "bearish_oob"):
        score += 30
        rationale_parts.append("auction out-of-balance (30)")
    elif state == "balance":
        score += 10
        rationale_parts.append("auction in balance (10)")

    # --- Location (20): within 0.5% of VAH/VAL/LVN ---
    def _near(level: float) -> bool:
        return level > 0 and abs(current_price - level) / level <= 0.005

    near_location = _near(volume_profile.vah) or _near(volume_profile.val)
    if not near_location:
        for lvn in volume_profile.lvns:
            if _near(lvn):
                near_location = True
                break
    if near_location:
        score += 20
        rationale_parts.append("at key location (20)")

    # --- Order Flow Quality (20) ---
    if stacked >= 3:
        score += 20
        rationale_parts.append("stacked imbalances>=3 (20)")
    elif stacked >= 1:
        score += 10
        rationale_parts.append("stacked imbalances>=1 (10)")

    confidence = score / MAX_SCORE
    tradeable = confidence >= min_confidence and trend != 0

    return {
        "score": score,
        "confidence": confidence,
        "tradeable": tradeable,
        "rationale": "; ".join(rationale_parts) if rationale_parts else "no confluence",
    }


def generate_entry_signal(
    trend: int,
    auction_state: Dict[str, Any],
    order_flow: Dict[str, Any],
    volume_profile: VolumeProfile,
    current_price: float,
    atr: float,
    account_balance: float = 10000.0,
    risk_per_trade_pct: float = 0.01,
    stop_loss_atr_multiplier: float = 1.5,
    fallback_pct: float = 0.004,
    min_rr: float = 2.0,
    min_confidence: float = 0.70,
    contract_multiplier: float = 1.0,
    timestamp: Any = None,
) -> TradeSignal:
    """Generate an entry signal if the four layers confluence.

    Fixed 2:1 reward:risk take-profit (``min_rr``) and 1% risk position sizing.
    """
    conf = check_confluence(
        trend, auction_state, order_flow, volume_profile, current_price, min_confidence
    )

    direction = "long" if trend > 0 else "short"

    base = TradeSignal(
        action="NONE",
        direction=None,
        entry_price=current_price,
        confidence=conf["confidence"],
        rationale=conf["rationale"],
        trend=trend,
        auction_state=auction_state.get("state", ""),
        order_flow_delta=float(order_flow.get("delta", 0.0)),
        imbalances_count=int(order_flow.get("stacked_imbalances", 0)),
        absorption_detected=bool(order_flow.get("absorption_detected", False)),
        timestamp=timestamp,
    )

    if not conf["tradeable"]:
        return base

    entry = current_price
    stop = calculate_stop_loss(
        entry, atr, direction, stop_loss_atr_multiplier, fallback_pct
    )
    risk = abs(entry - stop)
    if direction == "long":
        take_profit = entry + min_rr * risk
    else:
        take_profit = entry - min_rr * risk

    size = calculate_position_size(
        account_balance, risk_per_trade_pct, entry, stop, contract_multiplier
    )
    if size <= 0:
        return base

    base.action = "ENTER"
    base.direction = direction
    base.stop_loss = stop
    base.take_profit = take_profit
    base.position_size = size
    return base


def check_exit_conditions(
    position: Dict[str, Any],
    current_price: float,
    order_flow: Dict[str, Any],
    auction_state: Dict[str, Any],
    timestamp: Any = None,
) -> TradeSignal:
    """Decide whether to exit an open position.

    Exits on stop hit, take-profit hit, or an order-flow reversal. Fix #3: this
    function reads ``auction_state`` (correct spelling).
    """
    direction = position["direction"]
    entry = position["entry_price"]
    stop = position["stop_loss"]
    take_profit = position["take_profit"]

    def _exit(reason: str) -> TradeSignal:
        return TradeSignal(
            action="EXIT",
            direction=direction,
            entry_price=entry,
            stop_loss=stop,
            take_profit=take_profit,
            position_size=position.get("position_size", 0),
            rationale=reason,
            auction_state=auction_state.get("state", ""),
            order_flow_delta=float(order_flow.get("delta", 0.0)),
            timestamp=timestamp,
            exit_price=current_price,
        )

    if direction == "long":
        if current_price <= stop:
            return _exit("stop hit")
        if current_price >= take_profit:
            return _exit("take profit hit")
    else:
        if current_price >= stop:
            return _exit("stop hit")
        if current_price <= take_profit:
            return _exit("take profit hit")

    # Order-flow reversal exit.
    of_signal = order_flow.get("signal", "neutral")
    if direction == "long" and of_signal == "bearish" and order_flow.get("delta", 0.0) < 0:
        return _exit("order-flow reversal")
    if direction == "short" and of_signal == "bullish" and order_flow.get("delta", 0.0) > 0:
        return _exit("order-flow reversal")

    # Otherwise hold.
    return TradeSignal(
        action="HOLD",
        direction=direction,
        entry_price=entry,
        stop_loss=stop,
        take_profit=take_profit,
        position_size=position.get("position_size", 0),
        rationale="position open",
        auction_state=auction_state.get("state", ""),
        order_flow_delta=float(order_flow.get("delta", 0.0)),
        timestamp=timestamp,
    )
