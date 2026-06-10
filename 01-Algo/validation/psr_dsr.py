"""
Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR).

Reference: Bailey & Lopez de Prado, "The Sharpe Ratio Efficient Frontier"
(2012) and "The Deflated Sharpe Ratio" (2014).

Sharpe ratios here are NON-annualized (per-period), because the PSR standard
error formula is derived on the per-period SR. If you have an annualized SR,
divide by sqrt(periods_per_year) before passing it in, or pass the raw return
stream to the *_from_returns helpers which handle this.
"""

from __future__ import annotations

import math
import numpy as np

from ._gauss import norm_cdf, norm_ppf, EULER_MASCHERONI

_EPS = 1e-12


def _per_period_sharpe(returns) -> tuple[float, int, float, float]:
    """Return (per-period SR, n, skew, kurtosis_nonexcess)."""
    r = np.asarray(returns, dtype=float).ravel()
    r = r[np.isfinite(r)]
    n = r.size
    if n < 2:
        return 0.0, n, 0.0, 3.0
    sd = r.std(ddof=1)
    if sd < _EPS:
        return 0.0, n, 0.0, 3.0
    sr = r.mean() / sd
    sd0 = r.std(ddof=0)
    skew = float(np.mean(((r - r.mean()) / sd0) ** 3)) if sd0 > _EPS else 0.0
    kurt = float(np.mean(((r - r.mean()) / sd0) ** 4)) if sd0 > _EPS else 3.0
    return float(sr), int(n), skew, kurt


def _psr_core(sr: float, n: int, skew: float, kurt: float,
              sr_benchmark: float) -> float:
    """
    PSR given a per-period SR, sample size, skew and (non-excess) kurtosis.

    The Sharpe standard error accounts for non-normal returns:
        SE(SR) = sqrt( (1 - skew*SR + (kurt-1)/4 * SR^2) / (n-1) )
    PSR = Phi( (SR - SR*) / SE(SR) ).
    """
    if n < 2:
        return 0.0
    var = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    var = max(var, _EPS)
    se = math.sqrt(var / (n - 1))
    if se < _EPS:
        return 1.0 if sr > sr_benchmark else 0.0
    return norm_cdf((sr - sr_benchmark) / se)


def probabilistic_sharpe_ratio(returns, sr_benchmark: float = 0.0) -> float:
    """
    P(true SR > benchmark SR) given the observed track record.

    sr_benchmark is a *per-period* benchmark Sharpe (default 0 = "is the strategy
    better than a coin flip"). Returns a probability in [0, 1].
    """
    sr, n, skew, kurt = _per_period_sharpe(returns)
    return _psr_core(sr, n, skew, kurt, sr_benchmark)


def min_track_record_length(returns, sr_benchmark: float = 0.0,
                            confidence: float = 0.95) -> float:
    """
    Minimum number of periods needed for PSR to exceed `confidence`, given the
    observed SR/skew/kurtosis. Returns minTRL (can exceed n -> not yet
    significant).
    """
    sr, n, skew, kurt = _per_period_sharpe(returns)
    if abs(sr - sr_benchmark) < _EPS:
        return float("inf")
    z = norm_ppf(confidence)
    var = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    var = max(var, _EPS)
    return 1.0 + var * (z / (sr - sr_benchmark)) ** 2


def expected_max_sharpe(n_trials: int, sr_variance_across_trials: float) -> float:
    """
    Expected maximum (per-period) Sharpe from N independent trials with SR
    variance V, when the true SR is 0. Used as the DSR benchmark:

        E[max SR] ≈ sqrt(V) * ( (1-γ)*Φ^-1(1 - 1/N) + γ*Φ^-1(1 - 1/(N*e)) )

    where γ is the Euler-Mascheroni constant.
    """
    if n_trials < 1:
        return 0.0
    if n_trials == 1:
        return 0.0
    v = max(sr_variance_across_trials, 0.0)
    g = EULER_MASCHERONI
    q1 = norm_ppf(1.0 - 1.0 / n_trials)
    q2 = norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(v) * ((1.0 - g) * q1 + g * q2)


def deflated_sharpe_ratio(returns, n_trials: int,
                          sr_variance_across_trials: float) -> float:
    """
    Deflated Sharpe Ratio: PSR evaluated against the *expected maximum* SR that
    would arise from `n_trials` configurations even if none had real skill.

    A high DSR (e.g. > 0.95) means the strategy's SR is unlikely to be a fluke of
    selecting the best among many trials.

    Parameters
    ----------
    returns : the selected strategy's per-period return stream.
    n_trials : how many configurations/variations were tried during research.
    sr_variance_across_trials : variance of the per-period SRs across those trials.
    """
    sr, n, skew, kurt = _per_period_sharpe(returns)
    sr_star = expected_max_sharpe(n_trials, sr_variance_across_trials)
    return _psr_core(sr, n, skew, kurt, sr_star)
