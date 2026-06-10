"""Pure-numpy diagonal-Gaussian HMM with EM training.

All inference is causal: filtered_posteriors() uses only the forward pass.
This avoids the lookahead inherent in smoothed/Viterbi decoding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

LOG_2PI = float(np.log(2.0 * np.pi))


# ----------------------------------------------------------------------
# Standard scaler (causal: fit on train, transform on train/test)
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
    reg_covar: float = 1e-3
    seed: int = 42

    startprob_: np.ndarray = field(default=None, repr=False)
    transmat_: np.ndarray = field(default=None, repr=False)
    means_: np.ndarray = field(default=None, repr=False)      # (K, D) in scaled space
    covars_: np.ndarray = field(default=None, repr=False)     # (K, D) diagonal variances
    converged_: bool = False
    loglik_: float = float("nan")

    # ---- emissions -------------------------------------------------
    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        """(T, K) log N(x_t | means_k, diag(covars_k)) for diagonal Gaussian."""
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
        emis = np.exp(log_emis - log_emis.max(axis=1, keepdims=True))
        emis_shift = log_emis.max(axis=1)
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
            gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

            emis = np.exp(log_emis - log_emis.max(axis=1, keepdims=True))
            m = emis[1:] * beta[1:] / (c[1:, None] + 1e-300)
            xi_sum = self.transmat_ * (alpha[:-1].T @ m)

            # M-step
            self.startprob_ = gamma[0] / gamma[0].sum()
            self.transmat_ = xi_sum / (xi_sum.sum(axis=1, keepdims=True) + 1e-300)
            Nk = gamma.sum(axis=0) + 1e-300
            self.means_ = (gamma.T @ X) / Nk[:, None]
            diff2 = (X[:, None, :] - self.means_[None, :, :]) ** 2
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
        """Load a saved model JSON (params + scaler)."""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        p = d["parameters"]
        m = cls(n_states=d["config"]["n_components"])
        m.startprob_ = np.array(p["startprob"], float)
        m.transmat_ = np.array(p["transmat"], float)
        m.means_ = np.array(p["means"], float)
        covars_full = np.array(p["covars"], float)
        m.covars_ = np.diagonal(covars_full, axis1=1, axis2=2).copy()
        m.converged_ = d["metadata"].get("converged", False)
        m.loglik_ = d["metadata"].get("log_likelihood", float("nan"))
        sc = Scaler(
            mean=np.array(d["scaler"]["mean"], float),
            scale=np.array(d["scaler"]["scale"], float),
        )
        return m, sc
