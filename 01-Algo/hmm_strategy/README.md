# HMM Strategy — Causal Regime-Based Trading

A self-contained trading strategy package that uses a **pure-numpy causal Hidden
Markov Model** to detect market regimes, generates **filtered-posterior** signals
(with no lookahead), sizes positions using **ATR-based stops**, and runs an
honest **walk-forward backtest**.

## What this is

- **Regime detection**: 7-state Gaussian HMM on stationary features (log returns,
  intrabar range, log volume change).
- **Causal signals**: Uses *filtered* posteriors only `P(state_t | x_1..x_t)`.
  No Viterbi smoothing, no future leakage.
- **Position sizing**: ATR-based stop distances with a 0.15% per-session risk rule.
- **Honest backtest**: Walk-forward refit on rolling windows, fully out-of-sample.

## Quick start

```bash
# Install deps
pip install -r requirements.txt

# Run with defaults (BTC-USD hourly)
python -m hmm_strategy --config config.json

# Skip plot generation
python -m hmm_strategy --config config.json --no-plot

# Or copy config.json, edit, and point to it
python -m hmm_strategy --config my_config.json
```

## Output

- **Console**: regime summary table, signal edge (mean + t-stat), trade stats
  (trades, win rate, profit factor), and equity metrics (total return, Sharpe,
  max drawdown).
- **PNG plot**: equity curve saved to `equity_curve.png` (or the path set in
  `plot_filename`).

## Config schema

See `config.json` for defaults.

| Key | Default | Description |
|-----|---------|-------------|
| `ticker` | `BTC-USD` | Yahoo Finance ticker |
| `period` | `730d` | Data window |
| `interval` | `1h` | Bar interval |
| `n_states` | `7` | HMM hidden states |
| `confidence_gate` | `0.875` | Min posterior to trade (7/8) |
| `risk_pct_per_session` | `0.0015` | 0.15% account risk per session |
| `atr_period` | `14` | ATR lookback |
| `atr_multiplier` | `1.5` | Stop distance = ATR * multiplier |
| `window` | `3000` | Training window size |
| `refit_every` | `500` | Refit every N bars |
| `save_plot` | `true` | Save equity curve PNG |

## Package layout

```
hmm_strategy/
  __init__.py
  config.py           # Config dataclass + JSON I/O
  __main__.py         # CLI entry point
  engine/
    __init__.py
    hmm.py            # Pure-numpy DiagGaussianHMM + Scaler
    features.py       # build_features() — 3 stationary features
    data.py           # load_prices() — yfinance + CSV fallback
  strategy/
    __init__.py
    signals.py        # state_directions(), positions_from_posteriors()
    sizing.py         # ATR, position size from risk / stop
    core.py           # HMMStrategy — ties engine -> signal -> sizing
  backtest/
    __init__.py
    metrics.py        # perf, trade_stats, bucket_edge, tstat
    walkforward.py    # Walk-forward refit + causal inference
    runner.py         # run_backtest() — full pipeline
```

## Metrics reported

- **Total return** (equity curve end-to-start)
- **Sharpe** (annualized)
- **Max drawdown**
- **Win rate**
- **Profit factor**
- **Signal edge**: aligned next-bar return (mean + t-stat)
- **Trade count**
- **Regime summary table**: per-state expected return, volatility, direction

## Risk rule

> 0.15% per session risk. Position size = (account_value * risk_pct) / (ATR * multiplier).
> This is enforced in the sizing module; the backtest normalizes account equity to 1.0.

## No hmmlearn

This package uses a **pure-numpy HMM** from `hmm_regime_algo.py` for two reasons:
1. **No lookahead**: hmmlearn's `predict` uses smoothed posteriors (future-aware).
   We need filtered posteriors for trading.
2. **No dependency skew**: hmmlearn can fail to compile or break across environments.
   Numpy is portable.

## License

Private — for personal use.
