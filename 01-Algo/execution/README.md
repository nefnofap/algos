# execution — shared deployment engine for the 01-Algo strategies

One broker-agnostic engine that runs any of the four strategies (ORB, Trend
Following, HOD/LOD, ML bot) through a single execution path, sizes positions to
**your** standing risk rule, and routes orders to a broker — **PaperBroker** by
default (safe, no credentials) or **cTrader Open API** against a **demo** account.

**Paper-trade ready. Nothing here touches real capital unless you point it at a
funded account — and the default is paper.**

---

## Why this exists

The four strategies had backtest code but no live path, and *incompatible*
interfaces (ORB batch, Trend streaming, HOD/LOD array-batch, ML batch-only with
no stop/target). This package normalizes all of them behind one contract and one
engine, so you build/deploy once instead of four times.

## Architecture

```
execution/
  contracts.py        Bar, Intent, Position, Fill  (the normalized data model)
  strategy_adapter.py StrategyAdapter ABC: decide(window, position) -> Intent
  adapters/
    orb_adapter.py    wraps the ORB Backtester (default preset v2t)
    trend_adapter.py  wraps InstitutionalTrendAlgo.run_bar (already streaming)
    hodlod_adapter.py wraps generate_signal; BVC fallback splits OHLCV volume
    ml_adapter.py     live-inference wrapper + synthetic ATR bracket (NON-tradeable)
  risk.py             sizing to 0.15-0.20%/session + kill-switch + position cap
  engine.py           the loop: bar -> adapter -> risk -> broker -> journal
  brokers/
    base.py           BrokerClient ABC
    paper.py          PaperBroker (default; simulates bracket fills locally)
    ctrader.py        cTrader Open API client (OAuth+Protobuf -> demo account)
  feeds/csv_feed.py   replay a file or poll for newly-appended bars
  config.py  cli.py  requirements.txt  .env.example
```

Every adapter turns its strategy's native output into an `Intent`
(`action, side, entry, stop, target, confidence, meta`). The engine and brokers
never import strategy-specific types.

## Quick start (paper, no credentials)

```bash
# from inside 01-Algo/
python -m execution.cli run --strategy orb --broker paper \
    --symbol XAU --data path/to/XAU_5m_data.csv --replay \
    --risk-pct 0.0015 --journal orb_session.json
```

Swap `--strategy` for `trend`, `hodlod`, or `ml`. `--replay` runs the whole file
once; omit it for live file-polling (a separate data bot appends bars to the CSV).

### Risk rule

Sizing follows your CLAUDE.md standing rule, **not** the backtests' 1%/trade:
`--risk-pct 0.0015` = 0.15% of equity risked per trade, with a max-concurrent-
positions cap and a per-session loss **kill-switch** (`--session-loss-limit`,
default 0.6%). Quantity = `(equity × risk_pct) / |entry − stop|`, rounded *down*
to the lot step (never oversize).

## The ML bot is intentionally NON-tradeable

`ml_adapter.py` has `tradeable = False`. The engine will compute its signals (so
you can paper-observe) but **refuses to route its orders to a live broker** — the
ML edge is ~nil on real out-of-sample data (see `ml_trading_bot/CONVERSATION.md`).
It also has no native stop/target, so the adapter attaches a *synthetic* ATR
bracket purely so the risk/exit machinery has something to manage.

## cTrader live (demo) wiring

cTrader is C#-native; this connects from Python via the **Open API** (OAuth2 +
Protobuf over TLS). Steps:

1. `pip install ctrader-open-api twisted protobuf` (uncomment in requirements.txt).
2. Register an app at <https://openapi.ctrader.com/>, run the OAuth flow, get an
   access token for your **demo** trading account.
3. `cp execution/.env.example execution/.env` and fill in `CTRADER_CLIENT_ID`,
   `CTRADER_CLIENT_SECRET`, `CTRADER_ACCESS_TOKEN`, `CTRADER_ACCOUNT_ID`.
4. `python -m execution.cli run --strategy orb --broker ctrader --symbol XAUUSD
   --data path/to/live.csv`

`brokers/ctrader.py` documents the exact Open API message sequence
(`ProtoOAApplicationAuthReq` → `ProtoOAAccountAuthReq` → `ProtoOANewOrderReq`
with stopLoss/takeProfit → `ProtoOAReconcileReq` / `ProtoOAClosePositionReq`).
The auth handshake and order-send bodies are the only pieces that need your live
session to finish wiring — everything upstream (adapters, risk, engine) is done
and tested against PaperBroker. **Keep `CTRADER_HOST_TYPE=demo` until you've
passed the eval.**

## Tests

```bash
python -m pytest execution/tests -q
```

Covers: contract mapping for all four adapters, risk sizing math (0.15% rule,
kill-switch, max-positions, round-down), PaperBroker bracket fills (stop priority),
idempotent engine (no double-entry), CSV feed yields only new bars, and an
end-to-end paper run on real XAU data.

## Status

| Piece | State |
|---|---|
| contracts / adapter ABC | ✅ |
| risk (0.15-0.20% + kill-switch) | ✅ |
| PaperBroker | ✅ tested |
| engine + CSV feed | ✅ tested, runs on real XAU |
| 4 adapters | ✅ (ml flagged non-tradeable) |
| cTrader Open API client | ⚙️ scaffolded + documented; needs your demo credentials + the auth/order handshake finished |
| live tick streaming | ⬜ deferred (file polling for now) |

---

*Paper-trade tooling. Demo accounts only until validated. Not investment advice.*
