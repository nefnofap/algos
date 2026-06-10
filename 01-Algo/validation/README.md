# validation — shared validation harness for 01-Algo

Pure-Python + numpy. **No scipy / pandas required** (pandas Series are accepted).
This is the one shared implementation of the full quant-validation suite that all
four strategy projects asked for and none finished.

## Why this exists

The ORB, HOD/LOD, Trend-Following, and ML-bot conversations each ended with the
same unfinished request: a full institutional metrics dashboard with PSR/DSR, a
Probability of Backtest Overfitting (PBO) test, Combinatorial Purged
Cross-Validation (CPCV), and a 2020-2023 in-sample / 2024-2025 out-of-sample
split. Rather than build it four times, it lives here once.

## What's in it

| Module | What it does |
|---|---|
| `metrics.py` | Sharpe, Sortino, Calmar, CAGR, annual vol, max/avg drawdown, pain index, win rate, profit factor, skew, kurtosis, best/worst period, `evaluate_returns()` |
| `psr_dsr.py` | Probabilistic Sharpe Ratio, Deflated Sharpe Ratio, min track-record length, expected-max-Sharpe (Bailey & López de Prado) |
| `pbo.py` | Probability of Backtest Overfitting via CSCV (Combinatorially Symmetric Cross-Validation) |
| `cpcv.py` | Combinatorial Purged Cross-Validation splitter (purge + embargo) |
| `splits.py` | IS/OOS split by fraction or by date |
| `report.py` | `consolidated_report()` + `format_report()` — the full dashboard |
| `_gauss.py` | standalone `norm_cdf` / `norm_ppf` (so no scipy dependency) |

## Quick start

```python
import numpy as np
from validation import consolidated_report, format_report, is_oos_split

returns = ...                       # 1-D array of per-period returns (e.g. 0.012)
is_r, oos_r = is_oos_split(returns, is_fraction=0.7)

report = consolidated_report(
    returns, name="my strategy", periods_per_year=252,
    is_returns=is_r, oos_returns=oos_r,
    n_trials=35, sr_variance_across_trials=0.3,   # enables DSR
)
print(format_report(report))
```

PBO across a family of configurations you tried:

```python
from validation import pbo_from_returns_matrix
res = pbo_from_returns_matrix(
    {"cfg_a": ra, "cfg_b": rb, "cfg_c": rc},   # equal-length return arrays
    n_splits=16,
)
print(res["pbo"])      # > 0.5 => the selection process is likely overfit
```

CPCV splitter for model cross-validation without leakage:

```python
from validation import CombinatorialPurgedCV
cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo_pct=0.01)
for train_idx, test_idx in cv.split(n_samples=len(X)):
    ...
```

## Tests

```bash
# from inside 01-Algo/
python -m pytest validation/tests -q          # 29 tests
```

The tests check the **math against known properties**, not just that it runs:
- `norm_ppf` is the exact inverse of `norm_cdf`; known z-values (1.96 → 0.975)
- Sharpe scales by √periods; zero for constant returns
- max drawdown of `100→110→88` is exactly −20%
- CAGR of a series that doubles in 252 days is +100%
- PSR ≈ 0.5 when SR == benchmark; → 1 for a strong long track record
- DSR < PSR once you deflate for many trials
- PBO ≈ 0.5 for pure noise, but < 0.2 when one config is genuinely best
- CPCV split counts = C(n_groups, n_test_groups); embargo shrinks train sets

## Worked example on real data

`examples/validate_orb.py` runs the ORB strategy across its preset family on the
real 21-year XAU 5m data, builds the PBO matrix, and prints the full IS/OOS
dashboard:

```bash
python validation/examples/validate_orb.py --data path/to/XAU_5m_data.csv
```

Result (champion = v2t, IS = pre-2024, OOS = 2024-2025, DSR deflated for 4 presets):

```
                              Full       In-sample   Out-of-sample
CAGR                       +10.69%         +11.06%          +7.11%
Sharpe                      +2.031          +2.083          +1.478
Calmar                      +2.197          +2.273          +2.385
Max drawdown                -4.86%          -4.86%          -2.98%
Profit factor                2.767           2.832           2.155
PSR (>0)                   100.00%         100.00%          98.64%
Deflated Sharpe            100.00%         100.00%          77.26%
PBO (CSCV): 1.7% over 12870 partitions, 4 configs  (acceptable)
```

(Returns are per-trade account returns at 1% risk/trade; annualization uses the
observed ~26 trades/yr frequency.)

### A note on PBO interpretation

Kiro's original ORB log reported **PBO 58.5%** — that assessed dozens of
fine-grained filter variants. This harness, run over the **4-preset family**
(v1/v2c/v2g/v2t), reports **PBO 1.7%**: choosing v2g/v2t over v1 is *not* an
overfit decision. Both are valid PBO questions — they just ask about different
config sets. If you sweep many parameter variants, feed *those* into
`pbo_from_returns_matrix` to get the stricter number.

## Wiring it into the other strategies

`HOD/LOD`, `trend_following_algo`, and `ml_trading_bot` produce per-trade or
per-bar return streams from their backtest engines. To validate any of them,
collect that stream and call `consolidated_report(...)` exactly as in
`validate_orb.py`. The harness is strategy-agnostic — it only needs the returns.

---

*Validation tooling only. Not investment advice.*
