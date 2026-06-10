"""LVN Reaction Strategy v3 — full SPEC sec.10 recommendation set.

Builds on v2 (regime-gated fade+breakout, volume-confirmed). Adds the remaining
recommendations:
  * Session filter (liquid hours only)              [toggle: use_session]
  * Delta / footprint confirmation (OHLCV proxy)    [toggle: use_delta]
  * Partial profit-taking at first opposing node + move stop to breakeven
                                                     [toggle: partial_tp]
  * Setup confluence SCORE with a minimum threshold  [toggle: use_score]
  * HTF trend filter extended to fades (don't fade against the drift)
Already present from v1/v2 and kept: HVN:LVN ratio, candle-close confirmation,
ATR stop buffer, min-RR, chop filter, slippage+commission, HTF trend.

Stats-by-setup / by-year / by-session, walk-forward, CPCV/PBO and Monte-Carlo
live in analysis.py (run via run_v3.py).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from strategy import _atr, _ema, _confirmed_pivots, _build_profile, _valid_lvns
from strategy_v2 import _regime


@dataclass
class ParamsV3:
    swing_len: int = 15
    num_bins: int = 48
    max_lookback: int = 500
    band_mult: float = 0.5
    hvn_lvn_ratio: float = 2.5
    hvn_factor: float = 0.6
    touch_win: int = 10
    adx_n: int = 14; er_n: int = 20
    adx_trend: float = 25.0; adx_range: float = 20.0; er_trend: float = 0.40
    chop_vol_n: int = 100; chop_vol_hi: float = 1.5
    vol_avg_n: int = 20; vol_mult: float = 1.5
    rr_breakout: float = 2.0; rr_fade: float = 1.5
    breakout_size_mult: float = 0.5
    htf_ma_len: int = 200
    fade_with_trend: bool = True          # don't fade against the drift
    use_session: bool = False             # liquid-hours filter (index hour)
    sess_start_h: int = 12; sess_end_h: int = 21   # tune to data timezone
    use_delta: bool = True                # OHLCV delta-proxy confirmation
    partial_tp: bool = True               # take partial at first node + BE
    partial_frac: float = 0.5
    use_score: bool = True; min_score: int = 2
    risk_perc: float = 0.20
    atr_len: int = 14; atr_mult: float = 0.25; use_atr_buf: bool = True
    slippage_pts: float = 0.0; commission_pts: float = 0.0
    init_equity: float = 10_000.0


def _delta_proxy(o, h, l, c, v):
    """Signed volume proxy from candle structure: body fraction x volume.
    Positive = net buying, negative = net selling. Not true order flow, but a
    standard OHLCV approximation (no bid/ask)."""
    rng = np.maximum(h - l, 1e-9)
    return (c - o) / rng * v


def _dir_nodes(hvn_centers, poc, sw_hi, sw_lo, entry, side):
    cand = [x for x in hvn_centers]
    if poc is not None: cand.append(poc)
    if side > 0:
        if sw_hi is not None: cand.append(sw_hi)
        nodes = sorted(x for x in cand if x > entry)
    else:
        if sw_lo is not None: cand.append(sw_lo)
        nodes = sorted((x for x in cand if x < entry), reverse=True)
    return nodes


def run(df: pd.DataFrame, p: ParamsV3):
    o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float);  c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float); idx = df.index
    n = len(df)
    atr = _atr(h, l, c, p.atr_len); ema = _ema(c, p.htf_ma_len)
    reg = _regime(df, p)
    avgvol = pd.Series(v).rolling(p.vol_avg_n).mean().to_numpy()
    delta = _delta_proxy(o, h, l, c, v)
    adelta = pd.Series(np.abs(delta)).rolling(p.vol_avg_n).mean().to_numpy()
    hours = np.array([t.hour for t in pd.to_datetime(idx)])
    conf_hi, conf_lo = _confirmed_pivots(h, l, p.swing_len)

    sw_hi = sw_lo = sw_hi_ctr = sw_lo_ctr = None
    binvol = None; pr_low = w = None
    valid = []; hvn_centers = []; poc = None; have_prof = False
    BIG = 10 ** 9; bs_touch = bs_below = bs_above = BIG
    pos = None; equity = p.init_equity; trades = []; eq_curve = []
    warm = max(p.swing_len * 2 + 1, p.atr_len, p.er_n, p.adx_n, p.vol_avg_n, p.htf_ma_len) + 1
    last_lvn = None

    def book(reason, price, frac_of_init):
        # realize `frac_of_init` of the INITIAL size at `price`
        nonlocal equity
        sz = pos["init_size"] * frac_of_init
        fill = price - p.slippage_pts if pos["side"] > 0 else price + p.slippage_pts
        gross = (fill - pos["entry"]) * pos["side"] * sz
        equity += gross - p.commission_pts * sz
        pos["realized"] += gross - p.commission_pts * sz
        pos["size_rem"] -= sz
        pos["last_reason"] = reason
        return reason

    for i in range(n):
        if not np.isnan(conf_hi[i]): sw_hi, sw_hi_ctr = conf_hi[i], i - p.swing_len
        if not np.isnan(conf_lo[i]): sw_lo, sw_lo_ctr = conf_lo[i], i - p.swing_len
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
            half = w * p.band_mult; zone_hi, zone_lo = center + half, center - half
            bs_touch = 0 if (l[i] <= zone_hi and h[i] >= zone_lo) else bs_touch + 1
            bs_below = 0 if c[i] < zone_lo else bs_below + 1
            bs_above = 0 if c[i] > zone_hi else bs_above + 1
        else:
            bs_touch = bs_below = bs_above = BIG

        # ---------------- manage open position (partial TP + BE) ----------------
        if pos is not None and i > pos["i_entry"]:
            side = pos["side"]; done = False
            if not pos["partial_done"]:
                stop_hit = (l[i] <= pos["stop"]) if side > 0 else (h[i] >= pos["stop"])
                if stop_hit:
                    book("stop", pos["stop"], pos["size_rem"] / pos["init_size"]); done = True
                else:
                    if pos["has_partial"]:
                        t1_hit = (h[i] >= pos["t1"]) if side > 0 else (l[i] <= pos["t1"])
                        if t1_hit:
                            book("partial", pos["t1"], p.partial_frac)
                            pos["partial_done"] = True; pos["partial_hit"] = True
                            pos["stop"] = pos["entry"]            # move to breakeven
                    t2_hit = (h[i] >= pos["t2"]) if side > 0 else (l[i] <= pos["t2"])
                    if not done and t2_hit and (pos["partial_done"] or not pos["has_partial"]):
                        book("target", pos["t2"], pos["size_rem"] / pos["init_size"]); done = True
            else:
                stop_hit = (l[i] <= pos["stop"]) if side > 0 else (h[i] >= pos["stop"])
                t2_hit = (h[i] >= pos["t2"]) if side > 0 else (l[i] <= pos["t2"])
                if stop_hit:
                    book("breakeven", pos["stop"], pos["size_rem"] / pos["init_size"]); done = True
                elif t2_hit:
                    book("target", pos["t2"], pos["size_rem"] / pos["init_size"]); done = True
            if done or pos["size_rem"] <= 1e-9:
                lr = pos["last_reason"]
                reason = ("partial_" + lr) if pos["partial_hit"] else lr
                R = pos["realized"] / (pos["rpu"] * pos["init_size"]) if pos["rpu"] > 0 else np.nan
                trades.append(dict(side="long" if pos["side"] > 0 else "short",
                    setup=pos["setup"], score=pos["score"], t_entry=pos["t_entry"],
                    t_exit=idx[i], entry=pos["entry"], reason=reason,
                    bars=i - pos["i_entry"], R=R, pnl=pos["realized"], equity=equity))
                pos = None

        # ---------------- entries (scored, gated) ----------------
        def open_trade(side, setup, e_raw, stop, size_mult, rr_min, score):
            nonlocal pos, last_lvn
            e = e_raw + p.slippage_pts * side
            nodes = _dir_nodes(hvn_centers, poc, sw_hi, sw_lo, e, side)
            if not nodes:
                return
            t1 = nodes[0]; t2 = nodes[1] if len(nodes) >= 2 else nodes[0]
            risk = abs(e - stop); reward = abs(t2 - e)
            if risk <= 0 or reward / risk < rr_min:
                return
            if p.use_score and score < p.min_score:
                return
            has_partial = p.partial_tp and len(nodes) >= 2 and abs(t1 - t2) > 1e-9
            pos = dict(side=side, entry=e, stop=stop, init_size=base * size_mult / risk,
                       size_rem=base * size_mult / risk, t1=t1, t2=t2, has_partial=has_partial,
                       partial_done=False, partial_hit=False, i_entry=i, t_entry=idx[i],
                       setup=setup, score=int(score), rpu=risk, realized=0.0, last_reason="target")
            last_lvn = center

        if pos is None and has_lvn and i >= warm and i >= 1 and poc is not None:
            sess_ok = (not p.use_session) or (p.sess_start_h <= hours[i] < p.sess_end_h)
            r = reg[i]
            same = last_lvn is not None and abs(center - last_lvn) < w
            if sess_ok and r != "chop" and not same:
                buf = (p.atr_mult * atr[i]) if (p.use_atr_buf and not np.isnan(atr[i])) else 0.0
                base = equity * p.risk_perc / 100.0
                vol_ok = (not np.isnan(avgvol[i])) and v[i] >= p.vol_mult * avgvol[i]
                d_ok_long = (not p.use_delta) or delta[i] > 0
                d_ok_short = (not p.use_delta) or delta[i] < 0
                stretch = abs(c[i] - poc) > 2 * atr[i] if not np.isnan(atr[i]) else False
                up_trend = c[i] > ema[i]; dn_trend = c[i] < ema[i]
                if r == "trend":   # volume-confirmed breakout/continuation
                    if (c[i] > zone_hi and c[i-1] <= zone_hi and bs_touch <= p.touch_win
                            and vol_ok and up_trend and d_ok_long):
                        sc = 2 + int(delta[i] >= 0.3 * adelta[i]) + int(stretch)
                        open_trade(1, "breakout_long", c[i], zone_lo - buf,
                                   p.breakout_size_mult, p.rr_breakout, sc)
                    elif (c[i] < zone_lo and c[i-1] >= zone_lo and bs_touch <= p.touch_win
                            and vol_ok and dn_trend and d_ok_short):
                        sc = 2 + int(-delta[i] >= 0.3 * adelta[i]) + int(stretch)
                        open_trade(-1, "breakout_short", c[i], zone_hi + buf,
                                   p.breakout_size_mult, p.rr_breakout, sc)
                else:              # range -> fade LVN edge back toward POC (with drift)
                    drift_long_ok = (not p.fade_with_trend) or up_trend
                    drift_short_ok = (not p.fade_with_trend) or dn_trend
                    if (center > poc and h[i] >= zone_lo and c[i] < zone_lo and c[i-1] < zone_hi
                            and drift_short_ok):
                        sc = 1 + int(d_ok_short and delta[i] < 0) + int(vol_ok) + int(stretch)
                        open_trade(-1, "fade_short", c[i], zone_hi + buf, 1.0, p.rr_fade, sc)
                    elif (center < poc and l[i] <= zone_hi and c[i] > zone_hi and c[i-1] > zone_lo
                            and drift_long_ok):
                        sc = 1 + int(d_ok_long and delta[i] > 0) + int(vol_ok) + int(stretch)
                        open_trade(1, "fade_long", c[i], zone_lo - buf, 1.0, p.rr_fade, sc)

        unreal = (pos["size_rem"] * (c[i] - pos["entry"]) * pos["side"]) if pos else 0.0
        eq_curve.append((idx[i], equity + unreal))

    if pos is not None:
        book("eod", c[-1], pos["size_rem"] / pos["init_size"])
        lr = pos["last_reason"]; reason = ("partial_" + lr) if pos["partial_hit"] else lr
        R = pos["realized"] / (pos["rpu"] * pos["init_size"]) if pos["rpu"] > 0 else np.nan
        trades.append(dict(side="long" if pos["side"] > 0 else "short", setup=pos["setup"],
            score=pos["score"], t_entry=pos["t_entry"], t_exit=idx[-1], entry=pos["entry"],
            reason=reason, bars=n - 1 - pos["i_entry"], R=R, pnl=pos["realized"], equity=equity))

    eq = pd.Series([e for _, e in eq_curve], index=[t for t, _ in eq_curve], name="equity")
    return pd.DataFrame(trades), eq
