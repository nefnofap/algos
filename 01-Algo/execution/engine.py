"""
ExecutionEngine — the live loop.

For each incoming bar:
  1. notify the broker (simulated brokers check stop/target -> may emit a Fill)
  2. update the rolling window
  3. ask the adapter for an Intent
  4. on ENTER (and risk allows): size via RiskManager, place a bracket order
     on the broker (skipped if a position is already open -> idempotent)
  5. on EXIT: close any open position
  6. journal everything

Broker-agnostic and paper-safe: with PaperBroker nothing touches a real account.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from typing import Iterable, Optional

from .contracts import Bar, Intent, Fill
from .strategy_adapter import StrategyAdapter
from .brokers.base import BrokerClient
from .risk import RiskManager, RiskConfig
from .config import EngineConfig


class ExecutionEngine:
    def __init__(self, config: EngineConfig, adapter: StrategyAdapter,
                 broker: BrokerClient):
        self.cfg = config
        self.adapter = adapter
        self.broker = broker
        self.risk = RiskManager(config.risk, config.starting_equity)
        self.window: list[Bar] = []
        self.journal: list[dict] = []
        self._bars_seen = 0

    # ---- journaling ----

    def _log(self, kind: str, ts, **data) -> None:
        entry = {"kind": kind, "ts": str(ts), **data}
        self.journal.append(entry)

    def _record_fill(self, f: Fill) -> None:
        self._log("fill", f.ts, symbol=f.symbol, side=f.side, qty=f.qty,
                  price=f.price, fill_kind=f.kind, reason=f.reason, pnl=f.pnl)
        if f.kind in ("exit",):
            self.risk.on_close(f.pnl)

    # ---- main step ----

    def on_bar(self, bar: Bar) -> None:
        self._bars_seen += 1

        # 1. broker reacts to the bar first (stop/target fills on the prior position)
        for f in self.broker.on_bar(bar):
            self._record_fill(f)

        # 2. rolling window
        self.window.append(bar)
        if len(self.window) > self.cfg.window_size:
            self.window = self.window[-self.cfg.window_size:]

        # 3. ask the strategy
        if not self.adapter.ready(self.window):
            return
        position = self.broker.position(bar.symbol)
        intent = self.adapter.decide(self.window, position)

        # 4/5. act
        if intent.action == "EXIT" and position is not None:
            f = self.broker.close(bar.symbol, reason=intent.meta.get("reason", "exit"))
            if f:
                self._record_fill(f)
            return

        if intent.action == "ENTER":
            if not self.adapter.tradeable:
                self._log("blocked", bar.ts, reason="strategy flagged non-tradeable",
                          strategy=self.adapter.name)
                return
            if position is not None:
                self._log("skip", bar.ts, reason="position already open")
                return
            ok, why = self.risk.allows_entry(intent)
            if not ok:
                self._log("blocked", bar.ts, reason=why, side=intent.side)
                return
            qty = self.risk.size(intent, self.broker.equity())
            if qty <= 0:
                self._log("blocked", bar.ts, reason="qty rounded to 0", side=intent.side)
                return
            pos = self.broker.bracket_order(
                bar.symbol, intent.side, qty, intent.entry, intent.stop,
                intent.target)
            self.risk.on_open()
            self._log("enter", bar.ts, side=pos.side, qty=pos.qty,
                      entry=pos.entry, stop=pos.stop, target=pos.target,
                      confidence=intent.confidence,
                      setup=intent.meta.get("setup", ""),
                      rationale=intent.meta.get("rationale", ""))

    # ---- run ----

    def run(self, feed_bars: Iterable[Bar]) -> dict:
        for bar in feed_bars:
            self.on_bar(bar)
        # flatten any open position at end of run (paper convenience)
        open_pos = self.broker.position(self.cfg.symbol)
        if open_pos is not None:
            f = self.broker.close(self.cfg.symbol, reason="end_of_run")
            if f:
                self._record_fill(f)
        summary = self.summary()
        if self.cfg.journal_path:
            self.write_journal(self.cfg.journal_path, summary)
        return summary

    # ---- reporting ----

    def summary(self) -> dict:
        fills = [e for e in self.journal if e["kind"] == "fill"
                 and e["fill_kind"] == "exit"]
        pnls = [e["pnl"] for e in fills]
        wins = [p for p in pnls if p > 0]
        return {
            "strategy": self.adapter.name,
            "symbol": self.cfg.symbol,
            "broker": self.cfg.broker,
            "tradeable": self.adapter.tradeable,
            "bars_seen": self._bars_seen,
            "entries": len([e for e in self.journal if e["kind"] == "enter"]),
            "closed_trades": len(fills),
            "wins": len(wins),
            "win_rate": (len(wins) / len(fills)) if fills else 0.0,
            "total_pnl": sum(pnls),
            "ending_equity": self.broker.equity(),
            "halted": self.risk.state.halted,
            "halt_reason": self.risk.state.halt_reason,
        }

    def write_journal(self, path: str, summary: dict) -> None:
        with open(path, "w") as f:
            json.dump({"summary": summary, "journal": self.journal}, f,
                      indent=2, default=str)
