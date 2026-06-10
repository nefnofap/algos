"""
Tests for the validation harness. These check the math against KNOWN properties
and analytic edge cases — not just "does it run".

Run from inside 01-Algo/:  python -m pytest validation/tests -q
"""

import math

import numpy as np
import pytest

from validation import (
    sharpe_ratio, sortino_ratio, calmar_ratio, cagr, max_drawdown,
    returns_from_equity, equity_from_returns,
    probabilistic_sharpe_ratio, deflated_sharpe_ratio, min_track_record_length,
    expected_max_sharpe, probability_of_backtest_overfitting,
    pbo_from_returns_matrix, CombinatorialPurgedCV, is_oos_split,
    is_oos_split_by_date, consolidated_report, format_report,
)
from validation._gauss import norm_cdf, norm_ppf
from validation import metrics as M


# ----------------------------- gaussian helpers -----------------------------

def test_norm_cdf_known_values():
    assert norm_cdf(0.0) == pytest.approx(0.5, abs=1e-12)
    assert norm_cdf(1.0) == pytest.approx(0.8413447, abs=1e-6)
    assert norm_cdf(-1.96) == pytest.approx(0.025, abs=1e-4)
    assert norm_cdf(1.96) == pytest.approx(0.975, abs=1e-4)


def test_norm_ppf_is_cdf_inverse():
    for p in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
        assert norm_cdf(norm_ppf(p)) == pytest.approx(p, abs=1e-6)
    assert norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-4)


# ------------------------------- metrics ------------------------------------

def test_equity_returns_roundtrip():
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.015])
    # Prepend the initial point so the first return is recoverable.
    eq = np.concatenate([[100.0], equity_from_returns(r, initial=100.0)])
    back = returns_from_equity(eq)
    assert back.size == r.size
    assert np.allclose(back, r, atol=1e-9)


def test_sharpe_zero_for_constant_returns():
    assert sharpe_ratio(np.full(100, 0.001)) == 0.0  # zero variance guard


def test_sharpe_sign_and_scale():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 5000)
    s_daily = sharpe_ratio(r, periods_per_year=1)
    s_annual = sharpe_ratio(r, periods_per_year=252)
    assert s_annual == pytest.approx(s_daily * math.sqrt(252), rel=1e-9)
    assert s_annual > 0  # positive mean


def test_sortino_ge_sharpe_when_downside_small():
    # symmetric-ish but we just check sortino uses only downside dev
    r = np.array([0.02, 0.02, -0.01, 0.02, -0.01, 0.02])
    assert sortino_ratio(r, periods_per_year=1) > sharpe_ratio(r, periods_per_year=1)


def test_max_drawdown_known():
    # equity 100 -> 110 -> 88 (-20% from 110 peak) -> 99
    eq = np.array([100.0, 110.0, 88.0, 99.0])
    r = returns_from_equity(eq)
    assert max_drawdown(r) == pytest.approx(-0.2, abs=1e-9)


def test_max_drawdown_monotonic_up_is_zero():
    r = np.array([0.01, 0.02, 0.03, 0.01])
    assert max_drawdown(r) == pytest.approx(0.0, abs=1e-12)


def test_cagr_doubling_in_one_year():
    # 252 daily returns that double the account
    daily = 2.0 ** (1.0 / 252) - 1.0
    r = np.full(252, daily)
    assert cagr(r, periods_per_year=252) == pytest.approx(1.0, abs=1e-6)


def test_calmar_positive_when_profitable():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0008, 0.008, 2520)
    assert calmar_ratio(r, periods_per_year=252) > 0


def test_profit_factor_and_win_rate():
    r = np.array([0.10, -0.05, 0.10, -0.05])  # gains 0.2, losses 0.1
    assert M.profit_factor(r) == pytest.approx(2.0, abs=1e-9)
    assert M.win_rate(r) == pytest.approx(0.5, abs=1e-9)


def test_skew_kurtosis_normal_approx_zero():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 1, 200000)
    assert abs(M.skewness(r)) < 0.05
    assert abs(M.kurtosis(r, excess=True)) < 0.1


# ----------------------------- PSR / DSR ------------------------------------

def test_psr_half_at_zero_mean():
    # SR == benchmark (0) -> PSR ~ 0.5
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.01, 10000)
    assert probabilistic_sharpe_ratio(r, sr_benchmark=0.0) == pytest.approx(0.5, abs=0.05)


def test_psr_high_for_strong_track_record():
    rng = np.random.default_rng(4)
    r = rng.normal(0.001, 0.005, 5000)  # strong positive SR, big sample
    assert probabilistic_sharpe_ratio(r, sr_benchmark=0.0) > 0.99


def test_psr_in_unit_interval():
    rng = np.random.default_rng(5)
    for _ in range(20):
        r = rng.normal(rng.uniform(-0.001, 0.001), 0.01, 500)
        p = probabilistic_sharpe_ratio(r)
        assert 0.0 <= p <= 1.0


def test_min_trl_decreases_with_stronger_sr():
    rng = np.random.default_rng(6)
    weak = rng.normal(0.0002, 0.01, 3000)
    strong = rng.normal(0.002, 0.01, 3000)
    assert min_track_record_length(strong) < min_track_record_length(weak)


def test_expected_max_sharpe_grows_with_trials():
    v = 0.25
    e10 = expected_max_sharpe(10, v)
    e100 = expected_max_sharpe(100, v)
    e1000 = expected_max_sharpe(1000, v)
    assert 0 < e10 < e100 < e1000


def test_dsr_below_psr_when_many_trials():
    rng = np.random.default_rng(7)
    r = rng.normal(0.0012, 0.01, 2000)
    psr = probabilistic_sharpe_ratio(r, sr_benchmark=0.0)
    dsr = deflated_sharpe_ratio(r, n_trials=200, sr_variance_across_trials=0.5)
    # deflation against the expected best-of-200 must lower confidence
    assert dsr < psr


# ------------------------------- PBO / CSCV ---------------------------------

def test_pbo_low_for_one_genuinely_best_config():
    # config 0 is genuinely best everywhere; selection should NOT be overfit.
    rng = np.random.default_rng(8)
    T = 1200
    good = rng.normal(0.0015, 0.01, T)
    others = [rng.normal(0.0, 0.01, T) for _ in range(7)]
    M_mat = np.column_stack([good] + others)
    res = probability_of_backtest_overfitting(M_mat, n_splits=10)
    assert res["pbo"] < 0.2
    assert res["n_partitions"] == math.comb(10, 5)


def test_pbo_high_for_pure_noise():
    # all configs are pure noise -> IS-best is random -> PBO near 0.5
    rng = np.random.default_rng(9)
    T, N = 1200, 10
    M_mat = rng.normal(0.0, 0.01, (T, N))
    res = probability_of_backtest_overfitting(M_mat, n_splits=10)
    assert 0.35 <= res["pbo"] <= 0.65


def test_pbo_from_returns_matrix_wrapper():
    rng = np.random.default_rng(10)
    data = {f"cfg{i}": rng.normal(0.0, 0.01, 600) for i in range(6)}
    data["cfg0"] = rng.normal(0.002, 0.01, 600)
    res = pbo_from_returns_matrix(data, n_splits=6)
    assert "pbo" in res and 0.0 <= res["pbo"] <= 1.0
    assert res["config_names"][0] == "cfg0"


def test_pbo_rejects_odd_splits():
    M_mat = np.random.default_rng(11).normal(0, 0.01, (100, 4))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(M_mat, n_splits=5)


# ------------------------------- CPCV ---------------------------------------

def test_cpcv_split_count_and_coverage():
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo_pct=0.0)
    assert cv.n_splits() == math.comb(6, 2)
    n = 600
    splits = list(cv.split(n))
    assert len(splits) == math.comb(6, 2)
    for train, test in splits:
        # no overlap between train and test
        assert set(train).isdisjoint(set(test))
        assert test.size > 0 and train.size > 0


def test_cpcv_embargo_removes_neighbors():
    no_emb = CombinatorialPurgedCV(6, 2, embargo_pct=0.0)
    with_emb = CombinatorialPurgedCV(6, 2, embargo_pct=0.05)
    n = 600
    # with embargo, train sets should be strictly smaller (neighbors purged)
    tr0 = sum(len(tr) for tr, _ in no_emb.split(n))
    tr1 = sum(len(tr) for tr, _ in with_emb.split(n))
    assert tr1 < tr0


def test_cpcv_test_groups_must_be_fewer():
    with pytest.raises(ValueError):
        CombinatorialPurgedCV(n_groups=4, n_test_groups=4)


# ------------------------------- splits -------------------------------------

def test_is_oos_split_fraction():
    r = np.arange(100, dtype=float)
    is_r, oos_r = is_oos_split(r, is_fraction=0.7)
    assert is_r.size == 70 and oos_r.size == 30
    assert is_r[-1] == 69 and oos_r[0] == 70  # chronological


def test_is_oos_split_by_date():
    from datetime import datetime
    ts = [datetime(2020 + i // 12, i % 12 + 1, 1) for i in range(72)]  # 2020-2025
    vals = np.arange(72, dtype=float)
    is_v, oos_v = is_oos_split_by_date(ts, vals, datetime(2024, 1, 1))
    assert is_v.size == 48   # 2020-2023
    assert oos_v.size == 24  # 2024-2025


# ------------------------------- report -------------------------------------

def test_consolidated_report_structure_and_render():
    rng = np.random.default_rng(12)
    r = rng.normal(0.0008, 0.01, 1500)
    is_r, oos_r = is_oos_split(r, 0.7)
    rep = consolidated_report(
        r, name="unit-test", periods_per_year=252,
        is_returns=is_r, oos_returns=oos_r,
        n_trials=35, sr_variance_across_trials=0.3,
        trades_per_year=120,
    )
    assert "full" in rep and "in_sample" in rep and "out_of_sample" in rep
    assert rep["full"]["psr"] is not None
    assert rep["full"]["dsr"] is not None
    text = format_report(rep)
    assert "Validation report: unit-test" in text
    assert "Sharpe" in text and "PSR" in text


def test_report_handles_inf_and_none():
    # constant positive returns -> profit_factor inf, max_dd 0 -> calmar 0
    r = np.full(50, 0.001)
    rep = consolidated_report(r, name="edge", periods_per_year=1)
    text = format_report(rep)
    assert "inf" in text or "—" in text
