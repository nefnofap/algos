# 01-Algo — Algorithmic Trading Projects

This folder holds algorithmic trading strategies. Four of them were recovered and
finished from conversation logs with **app.kiro.dev** that hit their monthly usage
limit before delivering final code (recovered & completed 2026-06-07).

Each project folder contains:
- `conversation_raw.txt` — the original Kiro chat log
- `CONVERSATION.md` — a clean record of what was discussed, decided, where it left
  off, and what was done to finish it
- the runnable code, tests, and a `README.md`

---

## Projects

| Folder | Strategy | Code source | Status |
|---|---|---|---|
| [`orb_strategy/`](orb_strategy/CONVERSATION.md) | 15-min Institutional Opening Range Breakout | **Recovered from GitHub** (`nefnofap/orb`) | ✅ v2t trend filter finished; 21yr v2g verified +103.4% |
| [`hod_lod_algorithm/`](hod_lod_algorithm/CONVERSATION.md) | HOD/LOD reversal (order-flow absorption) | **Rebuilt from spec** (GitHub repo was empty) | ✅ 14 tests pass |
| [`trend_following_algo/`](trend_following_algo/CONVERSATION.md) | Trend Following — SMO (Structure + Momentum + Order Flow) | **Rebuilt from verbatim v1** + 6 bug-fixes | ✅ 27 tests pass |
| [`ml_trading_bot/`](ml_trading_bot/CONVERSATION.md) | LightGBM next-week direction classifier | **Rebuilt from spec** + bug-fix changelog | ✅ 13 tests pass |
| `lvn_reaction_strategy/` | LVN Reaction (Low Volume Node) | *(pre-existing — not from a Kiro log)* | Pine done, Python backtester deferred |
| [`validation/`](validation/README.md) | **Shared validation harness** (metrics, PSR/DSR, PBO/CSCV, CPCV, IS/OOS) | Built fresh | ✅ 29 tests pass; proven on real ORB data |
| [`execution/`](execution/README.md) | **Shared deployment engine** (adapters, risk, paper + cTrader brokers, CSV feed) | Built fresh | ✅ 16 tests pass; all 4 strategies run on real XAU; paper-trade ready |

---

## Recovery summary

The Kiro logs recorded code-writing as collapsed tool calls (`5 tools`,
`3 tools`…), so the **actual source code was not in the .txt files.** Recovery
went three ways:

1. **ORB** — the real, tested code was pushed to GitHub (`nefnofap/orb`) and was
   cloned back. The only unfinished piece (a daily trend filter Kiro was building
   when the limit hit) was completed and verified — see its CONVERSATION.md.
2. **HOD/LOD** — the GitHub repo `nefnofap/v1` turned out to be **empty** (code was
   never actually pushed), but the full v1 design was quoted verbatim in the log,
   so it was rebuilt from that.
3. **Trend Following & ML Bot** — sandboxes lost, nothing on GitHub. Trend
   Following had its full v1 quoted verbatim (rebuilt with 6 documented bug-fixes);
   the ML Bot had its spec + an exact bug-fix changelog (rebuilt corrected).

---

## ⚠️ Important caveats

- **All performance numbers from the rebuilds are on SYNTHETIC data** and are not
  indicative of live results. The synthetic generators produce clean regimes the
  strategies fit well by construction.
- The **ML bot's real-world edge is ~nil** — the tutorial's "81% accuracy" is
  look-ahead-bias inflated (see its CONVERSATION.md).
- **ORB** is the only one validated on real 21-year data, and even there the
  2024–2025 forward test was marginal (PBO 58.5%); the v2t trend filter is the
  mitigation.
- Backtests use 1%/trade risk; your standing live rule is 0.15–0.20%/session —
  reconcile sizing before any deployment.
- No project has a broker/execution layer. None of this is investment advice.

---

## What to do next (suggestions)

See the bottom of each `CONVERSATION.md` for per-project TODOs. The highest-value
shared next steps:

1. ✅ **Shared validation harness** — DONE (`validation/`). Full metrics suite +
   PSR/DSR + PBO/CSCV + CPCV + IS/OOS split, 29 tests, proven on real ORB data
   (v2t OOS: CAGR +7.1%, Sharpe +1.48, DSR 77%, PBO 1.7%).
2. **Get real data into the rebuilds.** ORB already runs on real XAU; wire the same
   `historicaldata` CSVs into HOD/LOD and Trend Following, then run each through
   `validation.consolidated_report` (see `validation/examples/validate_orb.py`)
   so their numbers mean something.
3. **Promote ORB** — it is the most mature and the only real-data winner. Focus
   effort there (validate v2t on more instruments) rather than spreading thin.
