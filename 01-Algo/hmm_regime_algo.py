"""
hmm_regime_algo.py
==================

Turn the BTC 7-state HMM regime detector (nefnofap/hmm) into a tradeable,
*causal* algorithm — and provide the machinery to walk-forward test it honestly.

Why this file exists
--------------------
The original engine labels regimes with smoothed / Viterbi decoding, which uses
the ENTIRE sequence (including future bars) to label the present. Trading on that
is the exact lookahead that faked HODLOD's edge earlier in this project. So here:

  * Trading decisions use FILTERED posteriors only:  P(state_t | x_1 .. x_t)
    via a causal forward recursion. Nothing after bar t touches the bar-t decision.
  * Direction per regime comes from the model's own emission mean for the
    `returns` feature (inverse-scaled), so it needs no realized future data.
  * A pure-numpy diagonal-Gaussian HMM with EM is included so the walk-forward
    test can REFIT on each expanding window (hmmlearn won't compile here, and a
    pretrained model would be in-sample to the test window anyway).

Feature definitions are copied EXACTLY from external/hmm/regime_detection.py so a
model fit here is comparable to the shipped btc_regime_model.json:
    returns       = log(close).diff()
    range         = (high - low) / close
    volume_change = log(volume).diff()   (zero volume ffilled)

No external ML deps — numpy (+ pandas only for feature building) is enough.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

LOG_2PI = float(np.log(2.0 * np.pi))


# ----------------------------------------------------------------------
# Features (must match external/hmm/regime_detection.py:build_features)
# ----------------------------------------------------------------------
def build_features(df) -> "pd.DataFrame":  # noqa: F821  (pandas typed loosely)
    """Construct the 3 stationary features the HMM trains on, in model order.

    df must have columns Open/High/Low/Close/Volume (yfinance style).
    Returns a DataFrame[returns, range, volume_change] with NaNs dropped.
    """
    import pandas as pd

    feats = pd.DataFrame(index=df.index)
    feats["returns"] = np.log(df["Close"]).diff()
    feats["range"] = (df["High"] - df["Low"]) / df["Close"]
    vol = df["Volume"].replace(0, np.nan).ffill()
    feats["volume_change"] = np.log(vol).diff()
    feats = feats.replace([np.inf, -np.inf], np.nan).dropna()
    return feats


# ----------------------------------------------------------------------
# Standard scaler (causal: fit on train slice only)
# ----------------------------------------------------------------------
@dataclass
class Scaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Scaler":
        mean = X.mean(axis=0)
        scale = X.std(axis=0, ddof=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        return cls(mean=mean, scale=scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale


# ----------------------------------------------------------------------
# Diagonal-covariance Gaussian HMM (pure numpy, EM / Baum-Welch)
# ----------------------------------------------------------------------
@dataclass
class DiagGaussianHMM:
    n_states: int = 7
    n_iter: int = 200
    tol: float = 1e-4
    reg_covar: float = 1e-3          # matches shipped min_covar
    seed: int = 42

    startprob_: np.ndarray = field(default=None, repr=False)
    transmat_: np.ndarray = field(default=None, repr=False)
    means_: np.ndarray = field(default=None, repr=False)     # (K, D) in scaled space
    covars_: np.ndarray = field(default=None, repr=False)    # (K, D) diagonal variances
    converged_: bool = False
    loglik_: float = float("nan")

    # ---- emissions -------------------------------------------------
    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        """(T, K) log N(x_t | means_k, diag(covars_k)) for diagonal Gaussian."""
        # (T, K, D)
        diff = X[:, None, :] - self.means_[None, :, :]
        var = self.covars_[None, :, :]
        log_prob = -0.5 * (LOG_2PI + np.log(var) + (diff * diff) / var)
        return log_prob.sum(axis=2)

    # ---- forward (causal) ------------------------------------------
    def _forward(self, log_emis: np.ndarray):
        """Scaled forward pass.

        Returns (alpha, c) where alpha[t] is the FILTERED posterior
        P(state_t | x_1..t) (rows sum to 1) and sum(log c) is the log-likelihood.
        """
        T, K = log_emis.shape
        # work from emissions in prob space but rescaled per-step to avoid underflow
        emis = np.exp(log_emis - log_emis.max(axis=1, keepdims=True))
        emis_shift = log_emis.max(axis=1)  # carried into loglik
        alpha = np.zeros((T, K))
        c = np.zeros(T)

        a0 = self.startprob_ * emis[0]
        c[0] = a0.sum()
        alpha[0] = a0 / (c[0] + 1e-300)
        for t in range(1, T):
            at = (alpha[t - 1] @ self.transmat_) * emis[t]
            c[t] = at.sum()
            alpha[t] = at / (c[t] + 1e-300)
        loglik = float(np.sum(np.log(c + 1e-300) + emis_shift))
        return alpha, c, loglik

    # ---- backward (for smoothing only — NOT used for trading) -------
    def _backward(self, log_emis: np.ndarray, c: np.ndarray) -> np.ndarray:
        T, K = log_emis.shape
        emis = np.exp(log_emis - log_emis.max(axis=1, keepdims=True))
        beta = np.zeros((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (self.transmat_ @ (emis[t + 1] * beta[t + 1])) / (c[t + 1] + 1e-300)
        return beta

    # ---- init via simple k-means -----------------------------------
    def _kmeans_init(self, X: np.ndarray, iters: int = 25):
        rng = np.random.default_rng(self.seed)
        T, D = X.shape
        centers = X[rng.choice(T, self.n_states, replace=False)].copy()
        labels = np.zeros(T, dtype=int)
        for _ in range(iters):
            d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new = d.argmin(axis=1)
            if np.array_equal(new, labels):
                labels = new
                break
            labels = new
            for k in range(self.n_states):
                m = labels == k
                if m.any():
                    centers[k] = X[m].mean(axis=0)
                else:
                    centers[k] = X[rng.integers(T)]
        return centers, labels

    # ---- fit (EM) --------------------------------------------------
    def fit(self, X: np.ndarray, warm_start: Optional["DiagGaussianHMM"] = None) -> "DiagGaussianHMM":
        T, D = X.shape
        K = self.n_states
        if warm_start is not None and warm_start.means_ is not None:
            self.startprob_ = warm_start.startprob_.copy()
            self.transmat_ = warm_start.transmat_.copy()
            self.means_ = warm_start.means_.copy()
            self.covars_ = warm_start.covars_.copy()
        else:
            centers, labels = self._kmeans_init(X)
            self.means_ = centers
            self.covars_ = np.array([
                X[labels == k].var(axis=0) if (labels == k).any() else X.var(axis=0)
                for k in range(K)
            ]) + self.reg_covar
            self.startprob_ = np.full(K, 1.0 / K)
            self.transmat_ = np.full((K, K), 1.0 / K)

        prev_ll = -np.inf
        for it in range(self.n_iter):
            log_emis = self._log_emission(X)
            alpha, c, loglik = self._forward(log_emis)
            beta = self._backward(log_emis, c)

            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300  # (T, K) smoothed posteriors

            # xi summed over t: expected transitions (vectorized, no Python loop).
            #   xi_sum = transmat * ( alpha[:-1].T @ (emis[1:]*beta[1:]/c[1:]) )
            emis = np.exp(log_emis - log_emis.max(axis=1, keepdims=True))
            m = emis[1:] * beta[1:] / (c[1:, None] + 1e-300)   # (T-1, K)
            xi_sum = self.transmat_ * (alpha[:-1].T @ m)        # (K, K)
            # M-step
            self.startprob_ = gamma[0] / gamma[0].sum()
            self.transmat_ = xi_sum / (xi_sum.sum(axis=1, keepdims=True) + 1e-300)
            Nk = gamma.sum(axis=0) + 1e-300
            self.means_ = (gamma.T @ X) / Nk[:, None]
            diff2 = (X[:, None, :] - self.means_[None, :, :]) ** 2   # (T, K, D)
            self.covars_ = np.einsum("tk,tkd->kd", gamma, diff2) / Nk[:, None] + self.reg_covar

            self.loglik_ = loglik
            if abs(loglik - prev_ll) < self.tol:
                self.converged_ = True
                break
            prev_ll = loglik
        return self

    # ---- inference -------------------------------------------------
    def filtered_posteriors(self, X: np.ndarray) -> np.ndarray:
        """P(state_t | x_1..t) — CAUSAL. Use this for trading."""
        alpha, _, _ = self._forward(self._log_emission(X))
        return alpha

    def smoothed_posteriors(self, X: np.ndarray) -> np.ndarray:
        """P(state_t | x_1..T) — uses future bars. For leak comparison ONLY."""
        log_emis = self._log_emission(X)
        alpha, c, _ = self._forward(log_emis)
        beta = self._backward(log_emis, c)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300
        return gamma

    def score(self, X: np.ndarray) -> float:
        return self._forward(self._log_emission(X))[2]

    # ---- (de)serialization ----------------------------------------
    @classmethod
    def from_shipped_json(cls, path) -> "tuple[DiagGaussianHMM, Scaler]":
        """Load the shipped btc_regime_model.json (params + scaler)."""
        d = json.loads(Path(path).read_text())
        p = d["parameters"]
        m = cls(n_states=d["config"]["n_components"])
        m.startprob_ = np.array(p["startprob"], float)
        m.transmat_ = np.array(p["transmat"], float)
        m.means_ = np.array(p["means"], float)
        covars_full = np.array(p["covars"], float)          # (K, D, D)
        m.covars_ = np.diagonal(covars_full, axis1=1, axis2=2).copy()  # (K, D)
        m.converged_ = d["metadata"].get("converged", False)
        m.loglik_ = d["metadata"].get("log_likelihood", float("nan"))
        sc = Scaler(mean=np.array(d["scaler"]["mean"], float),
                    scale=np.array(d["scaler"]["scale"], float))
        return m, sc


# ----------------------------------------------------------------------
# State -> direction, and positions
# ----------------------------------------------------------------------
def state_expected_returns(model: DiagGaussianHMM, scaler: Scaler) -> np.ndarray:
    """Per-state expected per-bar return (raw, un-scaled) from emission mean of
    feature 0 (`returns`). No future data involved."""
    return model.means_[:, 0] * scaler.scale[0] + scaler.mean[0]


def state_directions(model: DiagGaussianHMM, scaler: Scaler,
                     dead_zone_frac: float = 0.05) -> np.ndarray:
    """Map each state to {-1, 0, +1} by sign of its expected return, with a
    dead-zone of `dead_zone_frac` * (per-bar return std) to drop ~flat regimes."""
    exp_ret = state_expected_returns(model, scaler)
    dz = dead_zone_frac * scaler.scale[0]
    dirs = np.where(exp_ret > dz, 1, np.where(exp_ret < -dz, -1, 0))
    return dirs.astype(int)


def positions_from_posteriors(post: np.ndarray, directions: np.ndarray,
                              gate: float = 0.875) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decide a position in {-1,0,+1} per bar from posteriors.

    Trade the dominant state's direction only when its posterior prob >= gate.
    Returns (positions, top_state, top_prob).
    """
    top_state = post.argmax(axis=1)
    top_prob = post.max(axis=1)
    raw_dir = directions[top_state]
    pos = np.where(top_prob >= gate, raw_dir, 0).astype(int)
    return pos, top_state, top_prob


if __name__ == "__main__":
    # Self-check: load shipped model, print the regime -> direction map.
    here = Path(__file__).resolve().parent
    model, scaler = DiagGaussianHMM.from_shipped_json(here / "external" / "hmm" / "btc_regime_model.json")
    exp = state_expected_returns(model, scaler)
    dirs = state_directions(model, scaler)
    name = {1: "LONG", -1: "SHORT", 0: "flat"}
    print("shipped model: 7 states, log-lik =", round(model.loglik_, 2))
    print(f"{'state':>5} {'E[ret]/bar':>12} {'dir':>6}")
    for s in range(model.n_states):
        print(f"{s:>5} {exp[s]:>+12.6f} {name[int(dirs[s])]:>6}")
