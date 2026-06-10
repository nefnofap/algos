"""
Risk management: position sizing + session-level guardrails.

This is the SINGLE place sizing lives. The backtests all used 1%/trade; live
trading uses the user's standing rule from CLAUDE.md:

    0.15-0.20% risk per session (~0.45-0.60% combined across strategies).
    Do not oversize.

The RiskManager turns an Intent (which carries entry + stop) into a quantity,
and gates entries on:
  * max concurrent positions
  * a per-session realized-loss kill-switch
  * a sane stop being present (no stop -> no size -> no trade)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .contracts import Intent


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 0.0015      # 0.15% of equity at risk per trade
    max_concurrent_positions: int = 3
    # Kill-switch: stop opening new trades once cumulative realized loss this
    # session reaches this fraction of starting equity (e.g. 0.6% combined).
    session_loss_limit_pct: float = 0.006
    min_qty: float = 0.01                   # broker minimum order size
    qty_step: float = 0.01                  # broker lot step (round down to this)
    contract_value_per_point: float = 1.0   # account ccy P&L per 1.0 price move per unit


@dataclass
class RiskState:
    starting_equity: float
    open_positions: int = 0
    session_realized_pnl: float = 0.0
    halted: bool = False
    halt_reason: str = ""


class RiskManager:
    def __init__(self, config: RiskConfig, starting_equity: float):
        self.cfg = config
        self.state = RiskState(starting_equity=starting_equity)

    # ---- sizing ----

    def size(self, intent: Intent, equity: float) -> float:
        """
        Quantity such that (qty * risk_per_unit_in_ccy) ≈ risk_per_trade_pct *
        equity. Returns 0.0 if the trade can't be sized (no stop / zero risk).
        """
        rpu = intent.risk_per_unit
        if rpu is None:
            return 0.0
        risk_ccy = equity * self.cfg.risk_per_trade_pct
        risk_per_unit_ccy = rpu * self.cfg.contract_value_per_point
        if risk_per_unit_ccy <= 0:
            return 0.0
        raw = risk_ccy / risk_per_unit_ccy
        return self._round_qty(raw)

    def _round_qty(self, qty: float) -> float:
        if qty < self.cfg.min_qty:
            return 0.0
        step = self.cfg.qty_step
        # round DOWN to the nearest step (never oversize)
        n = int(qty / step + 1e-9)
        return round(n * step, 10)

    # ---- gating ----

    def allows_entry(self, intent: Intent) -> tuple[bool, str]:
        if self.state.halted:
            return False, f"session halted: {self.state.halt_reason}"
        if intent.action != "ENTER":
            return False, "not an entry intent"
        if intent.risk_per_unit is None:
            return False, "no stop -> cannot risk-size"
        if self.state.open_positions >= self.cfg.max_concurrent_positions:
            return False, "max concurrent positions reached"
        return True, "ok"

    # ---- bookkeeping (called by the engine on fills) ----

    def on_open(self) -> None:
        self.state.open_positions += 1

    def on_close(self, realized_pnl: float) -> None:
        self.state.open_positions = max(0, self.state.open_positions - 1)
        self.state.session_realized_pnl += realized_pnl
        loss_limit = -abs(self.cfg.session_loss_limit_pct) * self.state.starting_equity
        if self.state.session_realized_pnl <= loss_limit and not self.state.halted:
            self.state.halted = True
            self.state.halt_reason = (
                f"session loss limit hit "
                f"({self.state.session_realized_pnl:.2f} <= {loss_limit:.2f})"
            )

    def reset_session(self, equity: float) -> None:
        self.state = RiskState(starting_equity=equity)
