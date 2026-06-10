"""Unit tests for the shared SMC primitives.

These pin the Pine-equivalent semantics: confirmed-pivot timing, ATR/RMA values,
3-bar FVG geometry, and range overlap.
"""

import numpy as np

from qua_strategy import smc


def test_pivot_high_timing_and_value():
    # A clear peak at index 3 (value 10), left=right=2 confirms at index 5.
    high = np.array([1, 2, 3, 10, 3, 2, 1, 2], float)
    conf = smc.pivot_high(high, 2, 2)
    assert np.isnan(conf[3])          # not yet confirmed at the pivot bar
    assert conf[5] == 10.0            # confirmed `right`=2 bars later
    assert np.isnan(conf[:5]).all()


def test_pivot_low_timing_and_value():
    low = np.array([9, 8, 7, 1, 7, 8, 9, 8], float)
    conf = smc.pivot_low(low, 2, 2)
    assert conf[5] == 1.0
    assert np.isnan(conf[3])


def test_no_pivot_on_plateau():
    # Flat top -> strict inequality means no pivot.
    high = np.array([1, 5, 5, 5, 1, 1, 1], float)
    conf = smc.pivot_high(high, 1, 1)
    assert np.isnan(conf).all()


def test_atr_constant_range():
    # Every bar has range 2 and no gaps -> ATR converges to 2.
    n = 50
    high = np.full(n, 11.0)
    low = np.full(n, 9.0)
    close = np.full(n, 10.0)
    a = smc.atr(high, low, close, 14)
    assert abs(a[-1] - 2.0) < 1e-9


def test_rma_matches_wilder():
    x = np.arange(1, 21, dtype=float)
    r = smc.rma(x, 5)
    # seed = mean(1..5)=3 at idx4; next = (6-3)/5+3 = 3.6
    assert abs(r[4] - 3.0) < 1e-9
    assert abs(r[5] - 3.6) < 1e-9


def test_bearish_fvg():
    # bar0 high=10 low=8 ; bar1 ; bar2 high=6 -> high[2] < low[0] => bearish gap
    high = np.array([10, 9, 6, 6], float)
    low = np.array([8, 7, 5, 5], float)
    atr = np.full(4, 1.0)
    fvgs = smc.fair_value_gaps(high, low, atr, min_atr_mult=0.1)
    # confirmed at i=3: high[2]=6 < low[0]=8
    f = fvgs[3]
    assert f is not None and not f.bullish
    assert f.top == 8.0 and f.bot == 6.0


def test_bullish_fvg():
    high = np.array([6, 7, 10, 10], float)
    low = np.array([5, 6, 8, 8], float)
    atr = np.full(4, 1.0)
    fvgs = smc.fair_value_gaps(high, low, atr, min_atr_mult=0.1)
    f = fvgs[3]
    assert f is not None and f.bullish
    assert f.top == 8.0 and f.bot == 6.0


def test_overlap():
    assert smc.overlap(10, 8, 9, 7)       # ranges [8,10] & [7,9] overlap
    assert not smc.overlap(10, 8, 7, 6)   # [8,10] vs [6,7] disjoint
