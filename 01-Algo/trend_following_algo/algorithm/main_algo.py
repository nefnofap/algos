"""Main orchestrator: InstitutionalTrendAlgo.

Combines the three SMO layers per bar:
  - WHERE: volume profile + auction state (Structure)
  - WHEN:  Hull MA trend (Momentum)
  - GO/NO-GO: order-flow footprint (Order Flow)

Order flow uses a real footprint when tick data is supplied, otherwise a
SYNTHETIC PROXY where bar delta = close[-1] - close[-2].

v2 enhancements are implemented but OFF by default (see the v2_* flags). With all
flags off, behavior matches v1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .footprint import (
    aggregate_ticks_to_footprint,
    detect_absorption,
    detect_stacked_imbalances,
)
from .risk_management import update_trailing_stop
from .signal_generation import check_exit_conditions, generate_entry_signal
from .trend_detection import calculate_atr, hull_ma, label_trend
from .volume_profile import calculate_volume_profile, detect_auction_state
from .schemas import TradeSignal


@dataclass
class InstitutionalTrendAlgo:
    # --- v1 parameters ---
    atr_period: int = 14
    hull_period: int = 20
    imbalance_ratio: float = 3.0
    min_stacked_imbalances: int = 3
    absorption_volume_threshold: float = 2.0
    stop_loss_atr_multiplier: float = 1.5
    trailing_stop_atr_multiplier: float = 1.0
    trail_threshold_pct: float = 0.01
    fallback_pct: float = 0.004
    risk_per_trade_pct: float = 0.01
    min_confluence_confidence: float = 0.70
    min_rr: float = 2.0
    value_area_percentage: float = 0.70
    lvn_threshold: float = 0.5
    hvn_threshold: float = 1.5
    account_balance: float = 10000.0
    tick_size: float = 0.25
    contract_multiplier: float = 1.0
    profile_lookback: int = 100

    # --- v2 enhancements (off by default => v1 behavior) ---
    v2_atr_regime_filter: bool = False
    v2_atr_low_pct: float = 0.10
    v2_atr_high_pct: float = 0.90
    v2_mtf_hull: bool = False
    v2_mtf_hull_period: int = 50
    v2_hvn_take_profit: bool = False
    v2_breakeven_trail: bool = False
    v2_anti_proximity: bool = False
    v2_anti_proximity_min_rr: float = 1.0

    # --- position state ---
    in_position: bool = False
    position: Optional[Dict[str, Any]] = None
    previous_poc: Optional[float] = None
    last_volume_profile: Any = None
    last_auction_state: Optional[Dict[str, Any]] = None

    def _order_flow(
        self, df: pd.DataFrame, tick_data: Optional[List[Any]]
    ) -> Dict[str, Any]:
        """Compute the order-flow dict for the latest bar."""
        if tick_data:
            fp = aggregate_ticks_to_footprint(
                tick_data, self.tick_size, self.imbalance_ratio,
                timestamp=df.index[-1] if len(df.index) else None,
            )
            stacked = detect_stacked_imbalances(fp, self.min_stacked_imbalances)
            absorption = detect_absorption(fp, self.absorption_volume_threshold)
            delta = fp.bar_delta
            if stacked["bullish_stacked"] and not stacked["bearish_stacked"]:
                signal = "bullish"
            elif stacked["bearish_stacked"] and not stacked["bullish_stacked"]:
                signal = "bearish"
            else:
                signal = "bullish" if delta > 0 else "bearish" if delta < 0 else "neutral"
            return {
                "delta": float(delta),
                "signal": signal,
                "stacked_imbalances": int(stacked["count"]),
                "absorption_detected": bool(absorption["absorption_detected"]),
                "footprint": fp,
            }

        # SYNTHETIC PROXY: delta = close[-1] - close[-2].
        close = df["close"].to_numpy()
        if len(close) >= 2:
            delta = float(close[-1] - close[-2])
        else:
            delta = 0.0
        signal = "bullish" if delta > 0 else "bearish" if delta < 0 else "neutral"
        # Proxy stacked-imbalance count from consecutive same-direction closes.
        stacked_count = 0
        if len(close) >= 4:
            diffs = np.sign(np.diff(close[-4:]))
            if np.all(diffs > 0) or np.all(diffs < 0):
                stacked_count = 3
            elif abs(diffs.sum()) >= 2:
                stacked_count = 1
        return {
            "delta": delta,
            "signal": signal,
            "stacked_imbalances": stacked_count,
            "absorption_detected": False,
            "footprint": None,
        }

    def _nearest_opposing_hvn(
        self, direction: str, entry: float, vp
    ) -> Optional[float]:
        """v2: nearest HVN beyond entry in the trade direction (TP target)."""
        if not vp.hvn:
            return None
        if direction == "long":
            above = [h for h in vp.hvn if h > entry]
            return min(above) if above else None
        else:
            below = [h for h in vp.hvn if h < entry]
            return max(below) if below else None

    def run_bar(
        self, df: pd.DataFrame, tick_data: Optional[List[Any]] = None
    ) -> TradeSignal:
        """Process the latest bar of ``df`` and return a TradeSignal."""
        if len(df) < 2:
            return TradeSignal(action="NONE", rationale="insufficient data")

        timestamp = df.index[-1]
        current_price = float(df["close"].iloc[-1])

        # --- Momentum: Hull MA trend ---
        hull = hull_ma(df["close"], self.hull_period)
        trend_arr = label_trend(hull)
        trend = int(trend_arr[-1]) if len(trend_arr) else 0
        if pd.isna(hull.iloc[-1]):
            trend = 0

        atr_series = calculate_atr(df, self.atr_period)
        atr = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else 0.0
        if atr <= 0:
            atr = max(current_price * self.fallback_pct, 1e-9)

        # --- Structure: volume profile + auction state ---
        window = df.iloc[-self.profile_lookback :]
        # Use typical price as the price proxy for the profile.
        typical = (window["high"] + window["low"] + window["close"]) / 3.0
        vp = calculate_volume_profile(
            typical.to_numpy(),
            window["volume"].to_numpy(),
            value_area_percentage=self.value_area_percentage,
            lvn_threshold=self.lvn_threshold,
            hvn_threshold=self.hvn_threshold,
        )
        auction = detect_auction_state(current_price, vp, self.previous_poc)
        self.last_volume_profile = vp
        self.last_auction_state = auction
        self.previous_poc = vp.poc

        # --- Order flow ---
        order_flow = self._order_flow(df, tick_data)

        # --- Exits first if in a position ---
        if self.in_position and self.position is not None:
            exit_sig = check_exit_conditions(
                self.position, current_price, order_flow, auction, timestamp
            )
            if exit_sig.action == "EXIT":
                self.in_position = False
                self.position = None
                return exit_sig

            # HOLD: ratchet the trailing stop (and v2 breakeven if enabled).
            new_stop = self._update_stop(current_price, atr)
            self.position["stop_loss"] = new_stop
            exit_sig.stop_loss = new_stop
            return exit_sig

        # --- v2 ATR regime filter ---
        if self.v2_atr_regime_filter and self._atr_blocked(atr_series, atr):
            return TradeSignal(
                action="NONE",
                rationale="v2 ATR regime filter: skip chop/panic",
                trend=trend,
                auction_state=auction.get("state", ""),
                order_flow_delta=order_flow["delta"],
                timestamp=timestamp,
            )

        # --- v2 multi-timeframe Hull confirmation ---
        if self.v2_mtf_hull and not self._mtf_confirms(df, trend):
            return TradeSignal(
                action="NONE",
                rationale="v2 MTF Hull: slow trend disagrees",
                trend=trend,
                auction_state=auction.get("state", ""),
                order_flow_delta=order_flow["delta"],
                timestamp=timestamp,
            )

        # --- Entry ---
        signal = generate_entry_signal(
            trend=trend,
            auction_state=auction,
            order_flow=order_flow,
            volume_profile=vp,
            current_price=current_price,
            atr=atr,
            account_balance=self.account_balance,
            risk_per_trade_pct=self.risk_per_trade_pct,
            stop_loss_atr_multiplier=self.stop_loss_atr_multiplier,
            fallback_pct=self.fallback_pct,
            min_rr=self.min_rr,
            min_confidence=self.min_confluence_confidence,
            contract_multiplier=self.contract_multiplier,
            timestamp=timestamp,
        )

        if signal.action == "ENTER":
            # v2 HVN-aware take profit.
            if self.v2_hvn_take_profit:
                hvn_tp = self._nearest_opposing_hvn(signal.direction, signal.entry_price, vp)
                if hvn_tp is not None:
                    signal.take_profit = hvn_tp

            # v2 anti-proximity: reject if too little room to target.
            if self.v2_anti_proximity:
                risk = abs(signal.entry_price - signal.stop_loss)
                reward = abs(signal.take_profit - signal.entry_price)
                if risk > 0 and reward / risk < self.v2_anti_proximity_min_rr:
                    return TradeSignal(
                        action="NONE",
                        rationale="v2 anti-proximity: insufficient room to target",
                        trend=trend,
                        auction_state=auction.get("state", ""),
                        order_flow_delta=order_flow["delta"],
                        timestamp=timestamp,
                    )

            self.in_position = True
            self.position = {
                "direction": signal.direction,
                "entry_price": signal.entry_price,
                "stop_loss": signal.stop_loss,
                "take_profit": signal.take_profit,
                "position_size": signal.position_size,
                "atr": atr,
                "entry_timestamp": timestamp,
                "be_done": False,
            }
        return signal

    def _update_stop(self, current_price: float, atr: float) -> float:
        """Trailing-stop update, with optional v2 breakeven-then-trail logic."""
        pos = self.position
        direction = pos["direction"]
        entry = pos["entry_price"]
        stop = pos["stop_loss"]

        if self.v2_breakeven_trail:
            risk = abs(entry - pos.get("atr", atr) * self.stop_loss_atr_multiplier)
            if risk <= 0:
                risk = abs(entry - stop)
            move = (current_price - entry) if direction == "long" else (entry - current_price)
            # Breakeven at +0.5R.
            if not pos.get("be_done") and risk > 0 and move >= 0.5 * risk:
                stop = entry if direction == "long" else entry
                pos["be_done"] = True
            # ATR trail only after +1R.
            if risk > 0 and move >= 1.0 * risk:
                stop = update_trailing_stop(
                    stop, current_price, entry, atr, direction,
                    0.0, self.trailing_stop_atr_multiplier,
                )
            return stop

        # v1 trailing stop.
        return update_trailing_stop(
            stop, current_price, entry, atr, direction,
            self.trail_threshold_pct, self.trailing_stop_atr_multiplier,
        )

    def _atr_blocked(self, atr_series: pd.Series, atr: float) -> bool:
        """v2: block when ATR is in the bottom (chop) or top (panic) percentile."""
        vals = atr_series.dropna().to_numpy()
        if vals.size < 20:
            return False
        low = np.quantile(vals, self.v2_atr_low_pct)
        high = np.quantile(vals, self.v2_atr_high_pct)
        return atr <= low or atr >= high

    def _mtf_confirms(self, df: pd.DataFrame, trend: int) -> bool:
        """v2: a slower Hull MA must agree with the fast trend."""
        if len(df) < self.v2_mtf_hull_period + 2:
            return False
        slow = hull_ma(df["close"], self.v2_mtf_hull_period)
        if pd.isna(slow.iloc[-1]) or pd.isna(slow.iloc[-2]):
            return False
        slow_trend = 1 if slow.iloc[-1] > slow.iloc[-2] else -1
        return slow_trend == trend
