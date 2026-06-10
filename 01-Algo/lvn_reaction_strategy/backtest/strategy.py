"""LVN Reaction Strategy — backtest engine (Python port of pine/lvn_reaction.pine).

Differences vs the Pine version (intentional, more accurate where Python allows):
- Volume profile distributes each bar's volume across ALL bins its [low,high]
  spans (Pine used a coarse HL2 single-bin proxy).
- Valid-LVN set is recomputed only on profile rebuild (pivot confirmation) and
  cached; each bar just picks the nearest valid LVN to price (fast + faithful).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Params:
    swing_len: int = 15
    num_bins: int = 48
    max_lookback: int = 500
    band_mult: float = 0.5
    hvn_lvn_ratio: float = 2.5
    hvn_factor: float = 0.6          # HVN target threshold (x POC volume)
    touch_win: int = 10
    use_htf_trend: bool = True
    htf_ma_len: int = 200
    min_rr: float = 1.5
    risk_perc: float = 0.20          # % of equity risked per trade
    atr_len: int = 14
    atr_mult: float = 0.25
    use_atr_buf: bool = True
    allow_long: bool = True
    allow_short: bool = True
    slippage_pts: float = 0.0        # price units, applied per fill (both sides)
    commission_pts: float = 0.0      # price units, per round trip
    init_equity: float = 10_000.0


def _atr(high, low, close, n):
    h, l, c = high, low, close
    pc = np.empty_like(c); pc[0] = c[0]; pc[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    out = np.full_like(tr, np.nan)
    if len(tr) >= n:
        out[n - 1] = tr[:n].mean()
        for i in range(n, len(tr)):
            out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def _ema(x, n):
    out = np.full_like(x, np.nan, dtype=float)
    k = 2.0 / (n + 1.0)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out


def _confirmed_pivots(high, low, L):
    """Return (conf_hi, conf_lo): value confirmed AT bar i (known with L-bar
    lag), else NaN. Pivot center c -> confirmed at bar c+L."""
    n = len(high)
    conf_hi = np.full(n, np.nan)
    conf_lo = np.full(n, np.nan)
    for c in range(L, n - L):
        w_hi = high[c - L:c + L + 1]
        w_lo = low[c - L:c + L + 1]
        if high[c] == w_hi.max():
            conf_hi[c + L] = high[c]
        if low[c] == w_lo.min():
            conf_lo[c + L] = low[c]
    return conf_hi, conf_lo


def _build_profile(high, low, vol, start, end, pr_low, pr_high, nb):
    """Volume-by-price over bars [start, end], distributed across the bins each
    bar's [low, high] range spans."""
    binvol = np.zeros(nb)
    w = (pr_high - pr_low) / nb
    if w <= 0:
        return binvol, w
    for j in range(start, end + 1):
        lo_i = int(np.floor((low[j] - pr_low) / w))
        hi_i = int(np.floor((high[j] - pr_low) / w))
        lo_i = min(max(lo_i, 0), nb - 1)
        hi_i = min(max(hi_i, 0), nb - 1)
        span = hi_i - lo_i + 1
        share = vol[j] / span
        binvol[lo_i:hi_i + 1] += share
    return binvol, w


def _valid_lvns(binvol, pr_low, w, ratio):
    """List of (center, idx) for local-min bins whose nearest peak on EACH side
    is >= ratio x the bin's own volume (SPEC sec.2/3)."""
    nb = len(binvol)
    out = []
    for i in range(1, nb - 1):
        vi = binvol[i]
        if vi <= binvol[i - 1] and vi <= binvol[i + 1]:
            left_peak = binvol[:i].max() if i > 0 else 0.0
            right_peak = binvol[i + 1:].max() if i < nb - 1 else 0.0
            if left_peak >= ratio * vi and right_peak >= ratio * vi:
                out.append((pr_low + (i + 0.5) * w, i))
    return out


def _targets(hvn_centers, poc, sw_hi, sw_lo, entry, side):
    """Nearest structural node in trade direction (HVN -> POC -> swing)."""
    if side > 0:
        c = [x for x in hvn_centers if x > entry]
        if poc is not None and poc > entry:
            c.append(poc)
        if sw_hi is not None and sw_hi > entry:
            c.append(sw_hi)
        return min(c) if c else None
    else:
        c = [x for x in hvn_centers if x < entry]
        if poc is not None and poc < entry:
            c.append(poc)
        if sw_lo is not None and sw_lo < entry:
            c.append(sw_lo)
        return max(c) if c else None


def run(df: pd.DataFrame, p: Params):
    o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float);  c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float); idx = df.index
    n = len(df)
    atr = _atr(h, l, c, p.atr_len)
    ema = _ema(c, p.htf_ma_len)
    conf_hi, conf_lo = _confirmed_pivots(h, l, p.swing_len)

    sw_hi = sw_lo = None
    sw_hi_ctr = sw_lo_ctr = None
    binvol = None; pr_low = pr_high = w = None
    valid = []; hvn_centers = []; poc = None; have_prof = False

    BIG = 10 ** 9
    bs_touch = bs_below = bs_above = BIG
    pos = 0; entry = stop = tgt = size = 0.0
    entry_bar = -1; entry_time = None; setup = None; last_lvn = None
    equity = p.init_equity
    trades = []; eq_curve = []
    warm = max(p.swing_len * 2 + 1, p.htf_ma_len, p.atr_len) + 1

    for i in range(n):
        # --- update confirmed swings ---
        if not np.isnan(conf_hi[i]):
            sw_hi = conf_hi[i]; sw_hi_ctr = i - p.swing_len
        if not np.isnan(conf_lo[i]):
            sw_lo = conf_lo[i]; sw_lo_ctr = i - p.swing_len
        new_piv = (not np.isnan(conf_hi[i])) or (not np.isnan(conf_lo[i]))

        # --- rebuild profile on pivot confirmation ---
        if new_piv and sw_hi is not None and sw_lo is not None and sw_hi > sw_lo:
            pr_low, pr_high = min(sw_lo, sw_hi), max(sw_lo, sw_hi)
            start_ctr = min(sw_hi_ctr, sw_lo_ctr)
            look = min(p.max_lookback, i - start_ctr)
            if look > 5:
                binvol, w = _build_profile(h, l, v, i - look, i, pr_low, pr_high, p.num_bins)
                mx = binvol.max()
                poc = pr_low + (int(binvol.argmax()) + 0.5) * w if mx > 0 else None
                hvn_centers = [pr_low + (j + 0.5) * w for j in range(p.num_bins)
                               if binvol[j] >= p.hvn_factor * mx] if mx > 0 else []
                valid = _valid_lvns(binvol, pr_low, w, p.hvn_lvn_ratio)
                have_prof = len(valid) > 0

        # --- active LVN = nearest valid to price ---
        has_lvn = have_prof and len(valid) > 0
        zone_hi = zone_lo = center = None
        if has_lvn:
            center = min(valid, key=lambda t: abs(c[i] - t[0]))[0]
            half = w * p.band_mult
            zone_hi, zone_lo = center + half, center - half

        # --- interaction counters (Pine barssince on current zone) ---
        if has_lvn:
            bs_touch = 0 if (l[i] <= zone_hi and h[i] >= zone_lo) else bs_touch + 1
            bs_below = 0 if c[i] < zone_lo else bs_below + 1
            bs_above = 0 if c[i] > zone_hi else bs_above + 1
        else:
            bs_touch = bs_below = bs_above = BIG

        # --- manage open position (exits checked on bars after entry) ---
        if pos != 0 and i > entry_bar:
            exit_px = None; reason = None
            if pos > 0:
                if l[i] <= stop:           # stop checked first (conservative)
                    exit_px, reason = stop, "stop"
                elif h[i] >= tgt:
                    exit_px, reason = tgt, "target"
            else:
                if h[i] >= stop:
                    exit_px, reason = stop, "stop"
                elif l[i] <= tgt:
                    exit_px, reason = tgt, "target"
            if exit_px is not None:
                fill = exit_px - p.slippage_pts if pos > 0 else exit_px + p.slippage_pts
                gross = (fill - entry) if pos > 0 else (entry - fill)
                pnl = size * gross - p.commission_pts * size
                rpu = (entry - stop) if pos > 0 else (stop - entry)
                equity += pnl
                trades.append(dict(side="long" if pos > 0 else "short", setup=setup,
                    t_entry=entry_time, t_exit=idx[i], entry=entry, exit=fill,
                    stop=stop, target=tgt, reason=reason, bars=i - entry_bar,
                    R=gross / rpu if rpu > 0 else np.nan, pnl=pnl, equity=equity))
                pos = 0

        # --- entries (only when flat) ---
        if pos == 0 and has_lvn and i >= warm and i >= 1:
            trend_long = (not p.use_htf_trend) or c[i] > ema[i]
            trend_short = (not p.use_htf_trend) or c[i] < ema[i]
            same = last_lvn is not None and abs(center - last_lvn) < w
            long_brk = c[i] > zone_hi and c[i - 1] <= zone_hi and bs_touch <= p.touch_win
            short_brk = c[i] < zone_lo and c[i - 1] >= zone_lo and bs_touch <= p.touch_win
            buf = (p.atr_mult * atr[i]) if (p.use_atr_buf and not np.isnan(atr[i])) else 0.0
            if long_brk and p.allow_long and trend_long and not same:
                e = c[i] + p.slippage_pts; s = zone_lo - buf
                t = _targets(hvn_centers, poc, sw_hi, sw_lo, e, 1)
                risk = e - s
                if t is not None and risk > 0 and (t - e) / risk >= p.min_rr:
                    size = (equity * p.risk_perc / 100.0) / risk
                    pos, entry, stop, tgt = 1, e, s, t
                    entry_bar, entry_time = i, idx[i]
                    setup = "reclaim" if bs_below <= p.touch_win else "bounce"
                    last_lvn = center
            elif short_brk and p.allow_short and trend_short and not same:
                e = c[i] - p.slippage_pts; s = zone_hi + buf
                t = _targets(hvn_centers, poc, sw_hi, sw_lo, e, -1)
                risk = s - e
                if t is not None and risk > 0 and (e - t) / risk >= p.min_rr:
                    size = (equity * p.risk_perc / 100.0) / risk
                    pos, entry, stop, tgt = -1, e, s, t
                    entry_bar, entry_time = i, idx[i]
                    setup = "reclaim" if bs_above <= p.touch_win else "bounce"
                    last_lvn = center

        eq_curve.append((idx[i], equity))

    # --- mark-to-market any position still open at the last bar ---
    if pos != 0:
        fill = c[-1] - p.slippage_pts if pos > 0 else c[-1] + p.slippage_pts
        gross = (fill - entry) if pos > 0 else (entry - fill)
        pnl = size * gross - p.commission_pts * size
        rpu = (entry - stop) if pos > 0 else (stop - entry)
        equity += pnl
        trades.append(dict(side="long" if pos > 0 else "short", setup=setup,
            t_entry=entry_time, t_exit=idx[-1], entry=entry, exit=fill,
            stop=stop, target=tgt, reason="eod", bars=n - 1 - entry_bar,
            R=gross / rpu if rpu > 0 else np.nan, pnl=pnl, equity=equity))

    trades_df = pd.DataFrame(trades)
    eq = pd.Series([e for _, e in eq_curve], index=[t for t, _ in eq_curve], name="equity")
    return trades_df, eq
