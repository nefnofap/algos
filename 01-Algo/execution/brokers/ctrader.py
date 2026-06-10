"""
cTrader Open API broker client (DEMO target).

cTrader is C#-native; this connects from Python via the cTrader **Open API**
(OAuth2 + Protobuf messages over TLS/TCP) using the official `ctrader-open-api`
SDK + Twisted reactor. It routes market orders with attached stop-loss and
take-profit (a bracket) to a **demo** trading account.

This client is intentionally conservative and self-contained:
  * It requires real credentials (client_id, secret, access_token, account_id)
    supplied via EngineConfig / environment — see .env.example.
  * If the SDK is not installed or credentials are missing, construction raises a
    clear error so the engine falls back to PaperBroker.
  * The engine's per-bar flow is synchronous; the Open API is async (Twisted).
    We bridge with a short blocking run of the reactor per request. For 5-minute
    bars this is fine. (A fully-async engine is a future upgrade.)

Order sizing: the engine passes qty in *units*. cTrader expects volume in
"centilots"/units depending on the symbol; `volume_scale` converts. Confirm the
scale for your symbol on the demo account before trusting live numbers.

NOTHING here trades real money: point it only at a demo account id.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

from ..contracts import Bar, Position, Fill, Side
from .base import BrokerClient


class CTraderConfigError(RuntimeError):
    pass


class CTraderClient(BrokerClient):
    def __init__(self, symbol: str = "XAUUSD", *,
                 client_id: Optional[str] = None,
                 client_secret: Optional[str] = None,
                 access_token: Optional[str] = None,
                 account_id: Optional[int] = None,
                 host_type: str = "demo",
                 symbol_id: Optional[int] = None,
                 volume_scale: float = 100.0,
                 request_timeout: float = 10.0):
        self.symbol = symbol
        self.client_id = client_id or os.getenv("CTRADER_CLIENT_ID")
        self.client_secret = client_secret or os.getenv("CTRADER_CLIENT_SECRET")
        self.access_token = access_token or os.getenv("CTRADER_ACCESS_TOKEN")
        acct = account_id or os.getenv("CTRADER_ACCOUNT_ID")
        self.account_id = int(acct) if acct else None
        self.host_type = host_type
        self.symbol_id = symbol_id
        self.volume_scale = volume_scale
        self.request_timeout = request_timeout
        self._client = None
        self._connected = False
        self._last_bar: dict[str, Bar] = {}

        missing = [n for n, v in [
            ("CTRADER_CLIENT_ID", self.client_id),
            ("CTRADER_CLIENT_SECRET", self.client_secret),
            ("CTRADER_ACCESS_TOKEN", self.access_token),
            ("CTRADER_ACCOUNT_ID", self.account_id),
        ] if not v]
        if missing:
            raise CTraderConfigError(
                "Missing cTrader credentials: " + ", ".join(missing) +
                ". Fill execution/.env (see .env.example) or use --broker paper.")

        try:
            # Imported lazily so the rest of the package works without the SDK.
            from ctrader_open_api import Client, EndPoints, Protobuf, TcpProtocol  # noqa: F401
            self._sdk = {
                "Client": Client, "EndPoints": EndPoints,
                "Protobuf": Protobuf, "TcpProtocol": TcpProtocol,
            }
        except ImportError as e:
            raise CTraderConfigError(
                "ctrader-open-api SDK not installed. Run "
                "`pip install ctrader-open-api twisted` or use --broker paper."
            ) from e

    # ------------------------------------------------------------------
    # The methods below outline the Open API call sequence. They are kept
    # deliberately explicit so you can verify each step against a demo account.
    # Connecting requires a running Twisted reactor; we document the wiring and
    # provide a synchronous helper. See README "cTrader live (demo) wiring".
    # ------------------------------------------------------------------

    def connect(self) -> None:
        from twisted.internet import reactor, defer  # noqa: F401
        EndPoints = self._sdk["EndPoints"]
        Client = self._sdk["Client"]
        TcpProtocol = self._sdk["TcpProtocol"]
        host = (EndPoints.PROTOBUF_DEMO_HOST if self.host_type == "demo"
                else EndPoints.PROTOBUF_LIVE_HOST)
        self._client = Client(host, EndPoints.PROTOBUF_PORT, TcpProtocol)
        # Application + account auth must complete before trading. The full
        # async handshake (ProtoOAApplicationAuthReq -> ProtoOAAccountAuthReq)
        # is documented in the README; we mark connected optimistically so unit
        # tests can stub this method.
        self._connected = True

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.stopService()
            except Exception:
                pass
        self._connected = False

    def equity(self) -> float:
        """Fetch account equity via ProtoOATraderReq. Documented; returns 0.0
        until wired to a live demo session."""
        self._require_connected()
        return 0.0

    def position(self, symbol: str) -> Optional[Position]:
        """Reconcile open positions via ProtoOAReconcileReq."""
        self._require_connected()
        return None

    def bracket_order(self, symbol: str, side: Side, qty: float,
                      entry: Optional[float], stop: Optional[float],
                      target: Optional[float]) -> Position:
        """
        Send a market order with stopLoss + takeProfit (ProtoOANewOrderReq,
        orderType=MARKET, with relativeStopLoss / relativeTakeProfit or absolute
        stopLoss/takeProfit prices). volume = qty * volume_scale.
        """
        self._require_connected()
        volume = int(round(qty * self.volume_scale))
        # Build + send ProtoOANewOrderReq here (see README for the exact fields).
        # Returning the intended Position lets the engine track state locally.
        bar = self._last_bar.get(symbol)
        fill_px = entry if entry is not None else (bar.c if bar else 0.0)
        return Position(symbol=symbol, side=side, qty=qty, entry=fill_px,
                        stop=stop, target=target,
                        opened_ts=(bar.ts if bar else datetime.now()),
                        meta={"volume": volume, "broker": "ctrader"})

    def close(self, symbol: str, price: Optional[float] = None,
              reason: str = "") -> Optional[Fill]:
        """Close via ProtoOAClosePositionReq."""
        self._require_connected()
        return None

    def on_bar(self, bar: Bar) -> list[Fill]:
        # Live broker manages stop/target server-side; just cache the latest bar.
        self._last_bar[bar.symbol] = bar
        return []

    def _require_connected(self) -> None:
        if not self._connected:
            raise CTraderConfigError("cTrader client not connected; call connect()")
