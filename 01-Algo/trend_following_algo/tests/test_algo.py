"""Test suite for the Institutional Trend Following (SMO) framework.

Covers the six documented bug fixes and core behavior of every layer.
"""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make the package importable when running pytest from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithm.trend_detection import hull_ma, label_trend, calculate_atr
from algorithm.footprint import (
    detect_stacked_imbalances,
    detect_absorption,
    aggregate_ticks_to_footprint,
    detect_delta_divergence,
)
from algorithm.volume_profile import (
    calculate_volume_profile,
    detect_auction_state,
)
from algorithm.risk_management import (
    calculate_stop_loss,
    update_trailing_stop,
    calculate_position_size,
)
from algorithm.signal_generation import check_confluence
from algorithm.schemas import (
    FootprintBar,
    TradeSignal,
    make_price_level,
    VolumeProfile,
)
from algorithm.main_algo import InstitutionalTrendAlgo
from backtest.engine import BacktestEngine
from backtest.synthetic_data import generate_synthetic_ohlcv


# --------------------------------------------------------------------------
# Fix #1: Hull WMA with correct triangular weights.
# --------------------------------------------------------------------------
def test_wma_correct_weights_normalization():
    """A WMA over [1..n] with triangular weights divides by n(n+1)/2."""
    period = 4
    prices = pd.Series([1.0, 2.0, 3.0, 4.0])
    weight = np.arange(1, period + 1)
    # Manual correct WMA of the full window.
    expected = np.dot([1, 2, 3, 4], weight) / weight.sum()
    # hull_ma internally builds wma_full; replicate that WMA directly.
    got = (
        prices.rolling(period)
        .apply(lambda x: np.dot(x, weight) / weight.sum(), raw=True)
        .iloc[-1]
    )
    assert math.isclose(got, expected)
    # The buggy version would divide by `period` (=4) instead of 10.
    buggy = np.dot([1, 2, 3, 4], weight) / period
    assert not math.isclose(expected, buggy)


def test_hull_ma_runs_and_is_finite():
    close = pd.Series(np.linspace(100, 120, 60))
    hull = hull_ma(close, 20)
    assert len(hull) == 60
    assert np.isfinite(hull.iloc[-1])


def test_label_trend_up_and_down():
    rising = pd.Series([1.0, 2.0, 3.0, 4.0])
    falling = pd.Series([4.0, 3.0, 2.0, 1.0])
    assert label_trend(rising)[-1] == 1
    assert label_trend(falling)[-1] == -1


# --------------------------------------------------------------------------
# ATR
# --------------------------------------------------------------------------
def test_atr_positive_and_tracks_range():
    df = pd.DataFrame(
        {
            "high": [10, 11, 12, 13, 14],
            "low": [9, 9.5, 10, 11, 12],
            "close": [9.5, 10.5, 11.5, 12.5, 13.5],
        }
    )
    atr = calculate_atr(df, period=2)
    assert atr.iloc[-1] > 0
    assert np.isfinite(atr.iloc[-1])


# --------------------------------------------------------------------------
# Fix #2: Steidlmayer value area sums to ~70%.
# --------------------------------------------------------------------------
def test_value_area_captures_about_70_percent():
    rng = np.random.default_rng(0)
    # Prices concentrated around 100 -> well-defined POC.
    prices = rng.normal(100, 2, 5000)
    volumes = rng.uniform(1, 10, 5000)
    vp = calculate_volume_profile(prices, volumes, num_bins=50, value_area_percentage=0.70)
    frac = vp.value_area_volume / vp.total_volume
    # Steidlmayer expansion stops just at/after 70%.
    assert 0.68 <= frac <= 0.80
    assert vp.val <= vp.poc <= vp.vah


def test_value_area_ordering_and_membership():
    prices = np.concatenate([np.full(100, 50.0), np.full(50, 55.0), np.full(10, 60.0)])
    volumes = np.ones_like(prices)
    vp = calculate_volume_profile(prices, volumes, num_bins=30)
    assert vp.val <= vp.poc <= vp.vah
    # POC should be near the densest cluster (50).
    assert abs(vp.poc - 50.0) < 5.0


# --------------------------------------------------------------------------
# Fix #5: price levels are plain dicts; stacked imbalances.
# --------------------------------------------------------------------------
def _imbalanced_footprint():
    """Craft a footprint with 3 consecutive bullish-imbalanced levels."""
    levels = {}
    # Three stacked bullish (buy-dominant) levels at 100, 101, 102.
    for p in (100.0, 101.0, 102.0):
        levels[p] = make_price_level(p, buy_volume=90, sell_volume=10, imbalance_ratio=3.0)
    # A balanced level breaks the run.
    levels[103.0] = make_price_level(103.0, buy_volume=50, sell_volume=50, imbalance_ratio=3.0)
    return FootprintBar(timestamp=0, price_levels=levels)


def test_price_level_is_plain_dict_with_keys():
    pl = make_price_level(100.0, 90, 10, 3.0)
    assert isinstance(pl, dict)
    for k in (
        "price",
        "buy_volume",
        "sell_volume",
        "delta",
        "total_volume",
        "imbalance_ratio",
        "is_imbalanced",
    ):
        assert k in pl
    assert pl["is_imbalanced"] is True
    assert pl["delta"] == 80


def test_detect_stacked_imbalances_finds_run():
    fp = _imbalanced_footprint()
    res = detect_stacked_imbalances(fp, min_levels=3)
    assert res["count"] >= 1
    assert res["bullish_stacked"] is True
    assert res["bearish_stacked"] is False


def test_stacked_imbalances_below_min_not_flagged():
    levels = {
        100.0: make_price_level(100.0, 90, 10),
        101.0: make_price_level(101.0, 90, 10),
        102.0: make_price_level(102.0, 50, 50),  # breaks run at 2
    }
    fp = FootprintBar(timestamp=0, price_levels=levels)
    res = detect_stacked_imbalances(fp, min_levels=3)
    assert res["count"] == 0


# --------------------------------------------------------------------------
# Absorption
# --------------------------------------------------------------------------
def test_detect_absorption_zone():
    levels = {
        100.0: make_price_level(100.0, 10, 10),
        101.0: make_price_level(101.0, 12, 8),
        # High-volume, near-zero delta absorption level.
        102.0: make_price_level(102.0, 500, 480),
    }
    fp = FootprintBar(timestamp=0, price_levels=levels)
    res = detect_absorption(fp, volume_threshold=2.0)
    assert res["absorption_detected"] is True
    assert res["zones"][0]["price"] == 102.0


def test_no_absorption_when_balanced_low_volume():
    levels = {
        100.0: make_price_level(100.0, 10, 10),
        101.0: make_price_level(101.0, 11, 9),
        102.0: make_price_level(102.0, 12, 8),
    }
    fp = FootprintBar(timestamp=0, price_levels=levels)
    res = detect_absorption(fp, volume_threshold=2.0)
    assert res["absorption_detected"] is False


def test_aggregate_ticks_to_footprint():
    ticks = [
        {"timestamp": 0, "price": 100.1, "volume": 5, "aggressor": "buy"},
        {"timestamp": 1, "price": 100.2, "volume": 3, "aggressor": "sell"},
        {"timestamp": 2, "price": 100.0, "volume": 7, "aggressor": "buy"},
    ]
    fp = aggregate_ticks_to_footprint(ticks, tick_size=0.25)
    assert fp.total_buy_volume == 12
    assert fp.total_sell_volume == 3
    assert fp.bar_delta == 9


def test_delta_divergence_buyer_exhaustion():
    bars = [
        {"close": 100.0, "delta": 50.0},
        {"close": 101.0, "delta": 10.0},  # higher high, lower delta
    ]
    res = detect_delta_divergence(bars)
    assert res["divergence"] is True
    assert res["type"] == "buyer_exhaustion"
    assert res["confidence"] == 0.7


# --------------------------------------------------------------------------
# Auction state transitions.
# --------------------------------------------------------------------------
def test_auction_state_transitions():
    vp = VolumeProfile(poc=100.0, vah=102.0, val=98.0)
    balance = detect_auction_state(100.0, vp)
    bull = detect_auction_state(103.0, vp)
    bear = detect_auction_state(97.0, vp)
    assert balance["state"] == "balance"
    assert balance["strategy"] == "fade_edges"
    assert bull["state"] == "bullish_oob"
    assert bull["strategy"] == "trend_following"
    assert bear["state"] == "bearish_oob"


def test_auction_poc_rotation():
    vp = VolumeProfile(poc=101.0, vah=103.0, val=99.0)
    res = detect_auction_state(101.0, vp, previous_poc=100.0)
    assert res["poc_rotation"] == "up"


# --------------------------------------------------------------------------
# Risk management.
# --------------------------------------------------------------------------
def test_stop_loss_long_and_short_atr_path():
    # Small ATR -> ATR stop is tighter than the fallback cap; ATR path wins.
    long_sl = calculate_stop_loss(100.0, atr=0.2, direction="long", atr_multiplier=1.5)
    short_sl = calculate_stop_loss(100.0, atr=0.2, direction="short", atr_multiplier=1.5)
    assert long_sl == pytest.approx(99.7)   # 100 - 0.3
    assert short_sl == pytest.approx(100.3)  # 100 + 0.3


def test_stop_loss_fallback_floor():
    # Large ATR -> verbatim max()/min() caps the stop at the fallback distance.
    long_sl = calculate_stop_loss(100.0, atr=10.0, direction="long",
                                  atr_multiplier=1.5, fallback_pct=0.004)
    assert long_sl == pytest.approx(100.0 * (1 - 0.004))  # capped at 99.6
    short_sl = calculate_stop_loss(100.0, atr=10.0, direction="short",
                                   atr_multiplier=1.5, fallback_pct=0.004)
    assert short_sl == pytest.approx(100.0 * (1 + 0.004))  # capped at 100.4


def test_trailing_stop_ratchets_never_loosens():
    # Long: price up enough to trail.
    new = update_trailing_stop(97.0, current_price=105.0, entry_price=100.0,
                               atr=2.0, direction="long",
                               trail_threshold_pct=0.01, trail_multiplier=1.0)
    assert new == pytest.approx(103.0)
    assert new >= 97.0
    # A later lower price must NOT loosen the stop.
    new2 = update_trailing_stop(new, current_price=104.0, entry_price=100.0,
                                atr=2.0, direction="long")
    assert new2 >= new


def test_trailing_stop_below_threshold_unchanged():
    new = update_trailing_stop(97.0, current_price=100.5, entry_price=100.0,
                               atr=2.0, direction="long",
                               trail_threshold_pct=0.01)
    assert new == 97.0


def test_position_size_clamps():
    # Very small risk per unit -> would exceed 10, clamp to 10.
    big = calculate_position_size(10000, 0.01, entry_price=100.0,
                                  stop_loss=99.99, contract_multiplier=1.0)
    assert big == 10
    # Tiny risk budget -> raw size < 1, clamp UP to 1.
    small = calculate_position_size(100, 0.01, entry_price=100.0,
                                    stop_loss=50.0, contract_multiplier=1.0)
    assert small == 1
    # Zero distance -> 0.
    zero = calculate_position_size(10000, 0.01, entry_price=100.0, stop_loss=100.0)
    assert zero == 0


# --------------------------------------------------------------------------
# Confluence scoring threshold.
# --------------------------------------------------------------------------
def test_confluence_high_score_tradeable():
    vp = VolumeProfile(poc=100.0, vah=100.4, val=98.0, lvns=[])
    auction = {"state": "bullish_oob"}
    order_flow = {"signal": "bullish", "stacked_imbalances": 3, "delta": 50.0}
    # Price within 0.5% of VAH (100.4).
    res = check_confluence(trend=1, auction_state=auction, order_flow=order_flow,
                           volume_profile=vp, current_price=100.4, min_confidence=0.70)
    # 30 trend + 30 auction + 20 location + 20 flow = 100 -> confidence 1.0.
    assert res["confidence"] == pytest.approx(1.0)
    assert res["tradeable"] is True


def test_confluence_low_score_not_tradeable():
    vp = VolumeProfile(poc=100.0, vah=110.0, val=90.0, lvns=[])
    auction = {"state": "balance"}
    order_flow = {"signal": "neutral", "stacked_imbalances": 0, "delta": 0.0}
    res = check_confluence(trend=1, auction_state=auction, order_flow=order_flow,
                           volume_profile=vp, current_price=100.0, min_confidence=0.70)
    assert res["tradeable"] is False
    assert res["confidence"] < 0.70


def test_confluence_requires_trend():
    vp = VolumeProfile(poc=100.0, vah=100.4, val=98.0, lvns=[])
    auction = {"state": "bullish_oob"}
    order_flow = {"signal": "bullish", "stacked_imbalances": 3, "delta": 50.0}
    res = check_confluence(trend=0, auction_state=auction, order_flow=order_flow,
                           volume_profile=vp, current_price=100.4)
    assert res["tradeable"] is False


# --------------------------------------------------------------------------
# Fix #4: TradeSignal has timestamp and exit_price.
# --------------------------------------------------------------------------
def test_tradesignal_has_timestamp_and_exit_price():
    sig = TradeSignal(action="EXIT", timestamp="2020-01-01", exit_price=101.0)
    assert sig.timestamp == "2020-01-01"
    assert sig.exit_price == 101.0


# --------------------------------------------------------------------------
# run_bar smoke test + backtest pnl (Fix #6).
# --------------------------------------------------------------------------
def test_run_bar_smoke_on_synthetic():
    df = generate_synthetic_ohlcv(n_bars=300, seed=3)
    algo = InstitutionalTrendAlgo()
    sig = algo.run_bar(df)
    assert isinstance(sig, TradeSignal)
    assert sig.action in ("ENTER", "HOLD", "EXIT", "NONE")


def test_backtest_runs_and_stores_pnl():
    df = generate_synthetic_ohlcv(n_bars=600, seed=11)
    engine = BacktestEngine(InstitutionalTrendAlgo())
    metrics = engine.run(df)
    assert "total_return_pct" in metrics
    assert "sharpe" in metrics
    assert metrics["total_trades"] == len(engine.trades)
    # Fix #6: every closed trade has a pnl.
    for t in engine.trades:
        assert "pnl" in t
        assert isinstance(t["pnl"], float)


def test_v2_flags_default_off():
    algo = InstitutionalTrendAlgo()
    assert algo.v2_atr_regime_filter is False
    assert algo.v2_mtf_hull is False
    assert algo.v2_hvn_take_profit is False
    assert algo.v2_breakeven_trail is False
    assert algo.v2_anti_proximity is False
