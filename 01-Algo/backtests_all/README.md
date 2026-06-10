# backtests_all — one comparison table across all six strategies

Runs **ORB, qua (QML), liq-strat (A+), trend (SMO), HOD/LOD, pullback** on the
same real gold dataset and prints a single comparison table. Built 2026-06-09.

## Run
```bash
# from inside 01-Algo/
python -m backtests_all.run_all            # full run (~3 min)
python -m backtests_all.run_all --quick    # short windows, smoke test
```
Outputs: `results/all_strategies_summary.json` and `results/all_strategies_table.txt`,
plus per-strategy trade/equity logs under each strategy's `results*/` dir.

## How it fits together
- `data.py` — `load_ohlcv()` parses the broker CSV (`;`-delimited,
  `%Y.%m.%d %H:%M`) into a canonical lowercase-OHLCV frame; `resample()` to 1h/15m/4h;
  `caps()` for the pullback engine's capitalized columns.
- `report.py` — `summarize_trades()` reduces each strategy to one `StrategyResult`
  using `validation/metrics.py`. **avgR** is `mean(returns)/risk_pct` — expectancy
  in units of that strategy's own per-trade risk. **Sharpe** is annualized on a
  per-trade basis (trades/year), so it is comparable across trade rates.
- `run_all.py` — runs each strategy as an **isolated subprocess** (several repos
  ship a top-level `backtest`/`algorithm` package that would collide in one
  interpreter). Each runner writes a `result.json`; the orchestrator collects them
  and builds ORB's result from its native trade log.

## Data source
`../summarized results/data/XAUUSD_5m.csv` (real gold 5m, 2004→). Each strategy
runs on its natural timeframe and a window sized to keep the walk tractable:

| Strategy | TF | Default window | Engine |
|---|---|---|---|
| ORB (v2t) | 5m | 2018→ | native `orb_strategy` runner |
| qua (QML) | 1h | 2018→ | Python port (`../qua_strategy`) |
| liq-strat (A+) | 15m / 1h | 2020→ | Python port (`../liq_strategy`) |
| trend (SMO) | 4h | 2018→ | `../trend_following_algo` (real-data runner) |
| HOD/LOD | 5m sessions | 2020→ | `../hod_lod_algorithm` (BVC order-flow) |
| pullback | 1h | 2015→ | `../external/pullback-algo` (CSV-fed) |

## Read the numbers with these caveats
1. **qua / liq-strat are logic-approximations of Pine**, not bit-exact (no
   `strategy.*` fill engine, HTF `request.security`, or session tz parity). qua
   also **corrects a latent Pine neckline bug** that otherwise yields zero trades.
2. **hodlod's compounded return% is not trustworthy** — entry fills at stale
   favorable absorption levels inflate it (the project README's standing warning
   about these rebuilds). Read win% / avgR, and validate before believing return%.
3. **Different TFs/windows per strategy** → cross-comparison is *qualitative*.
4. **First pass only.** Risk = 1%/trade (repo defaults), not the 0.15-0.20%/session
   live rule. No walk-forward / PBO / DSR yet — pipe winners through `../validation`
   next (see `validation/examples/validate_orb.py`).
