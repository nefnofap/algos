"""LVN Reaction Strategy v2 — regime-gated, volume-confirmed.

What changed vs v1 (which was breakout-only, no volume gate, lost on 4/5):
  * REGIME GATE (ADX + Kaufman efficiency ratio):
      - trend regime  -> LVN BREAKOUT / continuation, WITH volume confirmation
                         (vol >= vol_mult x avg), 2:1 RR, half size.
      - range regime  -> FADE the LVN edge back toward POC / nearest HVN
                         (mean-reversion), full size.
      - chop regime   -> stand aside.
  * Volume confirmation on breakouts (the #1 missing filter in v1).
  * Per-setup targets: breakout -> next node beyond; fade -> POC / nearest HVN.

Reuses v1's profile / pivot / LVN machinery so the two are directly comparable.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from strategy import (_atr, _ema, _confirmed_pivots, _build_profile,
                      _valid_lvns, _targets)


@dataclass
class ParamsV2:
    swing_len: int = 15
    num_bins: int = 48
    max_lookback: int = 500
    band_mult: float = 0.5
    hvn_lvn_ratio: float = 2.5
    hvn_factor: float = 0.6
    touch_win: int = 10
    # regime
    adx_n: int = 14
    er_n: int = 20
    adx_trend: float = 25.0
    adx_range: float = 20.0
    er_trend: float = 0.40
    chop_vol_n: int = 100
    chop_vol_hi: float = 1.5
    # confirmation / risk
    vol_avg_n: int = 20
    vol_mult: float = 1.5         # breakout volume confirmation
    rr_breakout: float = 2.0
    rr_fade: float = 1.5
    breakout_size_mult: float = 0.5
    htf_ma_len: int = 200
    risk_perc: float = 0.20
    atr_len: int = 14
    atr_mult: float = 0.25
    use_atr_buf: bool = True
    slippage_pts: float = 0.0
    commission_pts: float = 0.0
    init_equity: float = 10_000.0


def _regime(df, p: ParamsV2):
    h, l, c = df["high"], df["low"], df["close"]
    up = h.diff(); dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / p.adx_n, adjust=False).mean()
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / p.adx_n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / p.adx_n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / p.adx_n, adjust=False).mean()
    er = c.diff(p.er_n).abs() / c.diff().abs().rolling(p.er_n).sum().replace(0, np.nan)
    atr_s = tr.rolling(p.adx_n).mean()
    volr = atr_s / atr_s.rolling(p.chop_vol_n).mean()
    reg = np.array(["range"] * len(df), dtype=object)
    reg[((adx > p.adx_trend) & (er > p.er_trend)).to_numpy()] = "trend"
    reg[((adx < p.adx_range) & (volr > p.chop_vol_hi)).to_numpy()] = "chop"
    return reg


def run(df: pd.DataFrame, p: ParamsV2):
    o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float);  c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float); idx = df.index
    n = len(df)
    atr = _atr(h, l, c, p.atr_len)
    ema = _ema(c, p.htf_ma_len)
    reg = _regime(df, p)
    avgvol = pd.Series(v).rolling(p.vol_avg_n).mean().to_numpy()
    conf_hi, conf_lo = _confirmed_pivots(h, l, p.swing_len)

    sw_hi = sw_lo = sw_hi_ctr = sw_lo_ctr = None
    binvol = None; pr_low = w = None
    valid = []; hvn_centers = []; poc = None; have_prof = False
    BIG = 10 ** 9
    bs_touch = bs_below = bs_above = BIG
    pos = 0; entry = stop = tgt = size = 0.0
    entry_bar = -1; entry_time = None; setup = None; last_lvn = None
    equity = p.init_equity; trades = []; eq_curve = []
    warm = max(p.swing_len * 2 + 1, p.atr_len, p.er_n, p.adx_n, p.vol_avg_n) + 1

    for i in range(n):
        if not np.isnan(conf_hi[i]):
            sw_hi = conf_hi[i]; sw_hi_ctr = i - p.swing_len
        if not np.isnan(conf_lo[i]):
            sw_lo = conf_lo[i]; sw_lo_ctr = i - p.swing_len
        new_piv = (not np.isnan(conf_hi[i])) or (not np.isnan(conf_lo[i]))
        if new_piv and sw_hi is not None and sw_lo is not None and sw_hi > sw_lo:
            pr_low, pr_high = min(sw_lo, sw_hi), max(sw_lo, sw_hi)
            look = min(p.max_lookback, i - min(sw_hi_ctr, sw_lo_ctr))
            if look > 5:
                binvol, w = _build_profile(h, l, v, i - look, i, pr_low, pr_high, p.num_bins)
                mx = binvol.max()
                poc = pr_low + (int(binvol.argmax()) + 0.5) * w if mx > 0 else None
                hvn_centers = [pr_low + (j + 0.5) * w for j in range(p.num_bins)
                               if binvol[j] >= p.hvn_factor * mx] if mx > 0 else []
                valid = _valid_lvns(binvol, pr_low, w, p.hvn_lvn_ratio)
                have_prof = len(valid) > 0

        has_lvn = have_prof and len(valid) > 0
        zone_hi = zone_lo = center = None
        if has_lvn:
            center = min(valid, key=lambda t: abs(c[i] - t[0]))[0]
            half = w * p.band_mult
            zone_hi, zone_lo = center + half, center - half
            bs_touch = 0 if (l[i] <= zone_hi and h[i] >= zone_lo) else bs_touch + 1
            bs_below = 0 if c[i] < zone_lo else bs_below + 1
            bs_above = 0 if c[i] > zone_hi else bs_above + 1
        else:
            bs_touch = bs_below = bs_above = BIG

        # --- manage open position (exits after entry bar) ---
        if pos != 0 and i > entry_bar:
            ex = None; reason = None
            if pos > 0:
                if l[i] <= stop: ex, reason = stop, "stop"
                elif h[i] >= tgt: ex, reason = tgt, "target"
            else:
                if h[i] >= stop: ex, reason = stop, "stop"
                elif l[i] <= tgt: ex, reason = tgt, "target"
            if ex is not None:
                fill = ex - p.slippage_pts if pos > 0 else ex + p.slippage_pts
                gross = (fill - entry) if pos > 0 else (entry - fill)
                pnl = size * gross - p.commission_pts * size
                rpu = (entry - stop) if pos > 0 else (stop - entry)
                equity += pnl
                trades.append(dict(side="long" if pos > 0 else "short", setup=setup,
                    t_entry=entry_time, t_exit=idx[i], entry=entry, exit=fill, reason=reason,
                    bars=i - entry_bar, R=gross / rpu if rpu > 0 else np.nan,
                    pnl=pnl, equity=equity))
                pos = 0

        # --- regime-gated entries (only when flat) ---
        if pos == 0 and has_lvn and i >= warm and i >= 1 and poc is not None:
            r = reg[i]
            buf = (p.atr_mult * atr[i]) if (p.use_atr_buf and not np.isnan(atr[i])) else 0.0
            base = equity * p.risk_perc / 100.0
            vol_ok = (not np.isnan(avgvol[i])) and v[i] >= p.vol_mult * avgvol[i]
            same = last_lvn is not None and abs(center - last_lvn) < w
            if r != "chop" and not same:
                if r == "trend":   # breakout / continuation, volume-confirmed
                    if c[i] > zone_hi and c[i-1] <= zone_hi and bs_touch <= p.touch_win and vol_ok and c[i] > ema[i]:
                        e = c[i] + p.slippage_pts; s = zone_lo - buf
                        t = _targets(hvn_centers, poc, sw_hi, sw_lo, e, 1); risk = e - s
                        if t and risk > 0 and (t - e) / risk >= p.rr_breakout:
                            size = base * p.breakout_size_mult / risk
                            pos, entry, stop, tgt = 1, e, s, t; entry_bar, entry_time = i, idx[i]
                            setup = "breakout_long"; last_lvn = center
                    elif c[i] < zone_lo and c[i-1] >= zone_lo and bs_touch <= p.touch_win and vol_ok and c[i] < ema[i]:
                        e = c[i] - p.slippage_pts; s = zone_hi + buf
                        t = _targets(hvn_centers, poc, sw_hi, sw_lo, e, -1); risk = s - e
                        if t and risk > 0 and (e - t) / risk >= p.rr_breakout:
                            size = base * p.breakout_size_mult / risk
                            pos, entry, stop, tgt = -1, e, s, t; entry_bar, entry_time = i, idx[i]
                            setup = "breakout_short"; last_lvn = center
                else:              # range -> fade the LVN edge back toward POC
                    if center > poc and h[i] >= zone_lo and c[i] < zone_lo and c[i-1] < zone_hi:
                        e = c[i] - p.slippage_pts; s = zone_hi + buf
                        t = _targets(hvn_centers, poc, sw_hi, sw_lo, e, -1); risk = s - e
                        if t and risk > 0 and (e - t) / risk >= p.rr_fade:
                            size = base / risk
                            pos, entry, stop, tgt = -1, e, s, t; entry_bar, entry_time = i, idx[i]
                            setup = "fade_short"; last_lvn = center
                    elif center < poc and l[i] <= zone_hi and c[i] > zone_hi and c[i-1] > zone_lo:
                        e = c[i] + p.slippage_pts; s = zone_lo - buf
                        t = _targets(hvn_centers, poc, sw_hi, sw_lo, e, 1); risk = e - s
                        if t and risk > 0 and (t - e) / risk >= p.rr_fade:
                            size = base / risk
                            pos, entry, stop, tgt = 1, e, s, t; entry_bar, entry_time = i, idx[i]
                            setup = "fade_long"; last_lvn = center

        eq_curve.append((idx[i], equity))

    if pos != 0:
        fill = c[-1] - p.slippage_pts if pos > 0 else c[-1] + p.slippage_pts
        gross = (fill - entry) if pos > 0 else (entry - fill)
        rpu = (entry - stop) if pos > 0 else (stop - entry)
        equity += size * gross - p.commission_pts * size
        trades.append(dict(side="long" if pos > 0 else "short", setup=setup,
            t_entry=entry_time, t_exit=idx[-1], entry=entry, exit=fill, reason="eod",
            bars=n - 1 - entry_bar, R=gross / rpu if rpu > 0 else np.nan,
            pnl=size * gross, equity=equity))

    eq = pd.Series([e for _, e in eq_curve], index=[t for t, _ in eq_curve], name="equity")
    return pd.DataFrame(trades), eq
