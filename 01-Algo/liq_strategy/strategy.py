"""liq_strategy — Python port of the A+ Advanced Liquidity Pine strategy.

Provenance: ported from ``aplus_liquidity_strategy.pine`` (GitHub
``nefnofap/liq-strat``), 2026-06-09. The original Pine + README are kept in this
folder for reference.

Multi-timeframe ICT/SMC model:
  HTF (default 1h): CHoCH -> continuation BOS = "A-Type" structure; POI = last
    opposite-color HTF order block (demand for longs, supply for shorts).
  Chart TF (default 15m): wait for price to sweep engineered liquidity AND tap
    the POI, inside a London/New York session, then confirm with an LTF fractal
    CHoCH + an engulfing candle -> entry.
  Risk: SL beyond the swept extreme + ATR buffer, TP at R-multiple, BE at 1R,
    50% partial at 2R, chandelier trail on the runner.

Documented differences from Pine (so numbers are read correctly):
  * **Sizing** risks ``risk_pct`` of equity/trade (default 2%, matching the Pine
    ``default_qty_value = 2``); a trade returns ``risk_pct × R_net`` where R_net
    blends the partial and runner legs.
  * **Fills** are bar-resolution with stop-priority when stop and target are both
    touched in one bar; no intrabar tick path.
  * **HTF alignment** uses only HTF bars closed at/before the chart bar (no
    lookahead), approximating Pine ``request.security(... lookahead_off)``.
  * **Session timezone**: the broker CSV is not GMT. ``session_shift_hours`` maps
    bar time to the session reference; calibrate per feed (see run_backtest).
  * **Costs** omitted this first pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Optional

import numpy as np
import pandas as pd

from qua_strategy import smc


@dataclass
class LiqParams:
    htf_piv: int = 5
    ltf_piv: int = 2
    eng_body_r: float = 1.0
    use_london: bool = True
    use_ny: bool = True
    block_asia: bool = True
    session_shift_hours: float = 0.0     # add to bar ts -> session reference tz
    rr_target: float = 3.0
    be_at_r: float = 1.0
    part_r: float = 2.0
    part_pct: float = 50.0
    sl_buf_atr: float = 0.15
    trail_on: bool = True
    chand_len: int = 22
    chand_mul: float = 3.0
    poi_expire: int = 50                 # chart bars
    atr_period: int = 14
    risk_pct: float = 0.02


@dataclass
class LiqTrade:
    side: str
    entry_ts: pd.Timestamp
    entry_px: float
    sl: float
    tp: float
    exit_ts: Optional[pd.Timestamp] = None
    r_multiple: float = 0.0
    reason: str = ""


def _htf_atype_events(htf: pd.DataFrame, p: LiqParams):
    """Walk closed HTF bars -> list of A-Type POI events.

    Each event = (close_time, poi_dir, poi_top, poi_bot). ``close_time`` is when
    the signal is actionable (the HTF bar's close), used to gate chart bars.
    """
    o = htf["open"].to_numpy(float); h = htf["high"].to_numpy(float)
    l = htf["low"].to_numpy(float); c = htf["close"].to_numpy(float)
    idx = htf.index
    n = len(htf)
    if n == 0:
        return []
    ph = smc.pivot_high(h, p.htf_piv, p.htf_piv)
    pl = smc.pivot_low(l, p.htf_piv, p.htf_piv)
    # HTF bar duration to stamp the close time.
    freq = (idx[1] - idx[0]) if n > 1 else pd.Timedelta(hours=1)

    swHi = np.nan; swLo = np.nan
    bearOB = bullOB = None
    bias = 0; chochUp = chochDn = False
    events = []
    for j in range(n):
        # order block from this just-closed bar
        if c[j] < o[j]:
            bearOB = (h[j], l[j])
        elif c[j] > o[j]:
            bullOB = (h[j], l[j])
        # confirmed swings
        if np.isfinite(ph[j]):
            swHi = ph[j]
        if np.isfinite(pl[j]):
            swLo = pl[j]
        cprev = c[j - 1] if j > 0 else c[j]
        bosUp = np.isfinite(swHi) and c[j] > swHi and cprev <= swHi
        bosDn = np.isfinite(swLo) and c[j] < swLo and cprev >= swLo

        aBull = aBear = False
        if bosUp:
            if bias == -1:
                chochUp = True; chochDn = False; bias = 1
            else:
                if chochUp:
                    aBull = True; chochUp = False
                bias = 1
        if bosDn:
            if bias == 1:
                chochDn = True; chochUp = False; bias = -1
            else:
                if chochDn:
                    aBear = True; chochDn = False
                bias = -1

        close_time = idx[j] + freq
        if aBull and bearOB is not None:
            events.append((close_time, 1, bearOB[0], bearOB[1]))
        if aBear and bullOB is not None:
            events.append((close_time, -1, bullOB[0], bullOB[1]))
    return events


def _in_session(t: time, start: time, end: time) -> bool:
    return start <= t < end


def backtest(chart: pd.DataFrame, htf: pd.DataFrame, p: LiqParams = LiqParams()):
    """Run the A+ Liquidity strategy. ``chart`` and ``htf`` are canonical OHLCV.

    Returns ``(trades, returns, equity)``.
    """
    events = _htf_atype_events(htf, p)
    ev_i = 0

    o = chart["open"].to_numpy(float); h = chart["high"].to_numpy(float)
    l = chart["low"].to_numpy(float); c = chart["close"].to_numpy(float)
    idx = chart.index
    n = len(chart)

    atr = smc.atr(h, l, c, p.atr_period)
    catr = smc.atr(h, l, c, p.chand_len)
    ph = smc.pivot_high(h, p.ltf_piv, p.ltf_piv)
    pl = smc.pivot_low(l, p.ltf_piv, p.ltf_piv)
    # rolling extremes for the chandelier
    hi_roll = pd.Series(h, index=idx).rolling(p.chand_len).max().to_numpy()
    lo_roll = pd.Series(l, index=idx).rolling(p.chand_len).min().to_numpy()

    shift = pd.Timedelta(hours=p.session_shift_hours)
    LOND = (time(7, 0), time(10, 0))
    NY = (time(12, 0), time(15, 0))
    ASIA = (time(0, 0), time(6, 0))

    # POI / sweep state
    poi_active = False; poi_dir = 0; poi_top = poi_bot = np.nan
    poi_born = -1; poi_mitig = False; sweep_done = False
    sweep_level = np.nan; sweep_extreme = np.nan
    ltf_last_hi = ltf_last_lo = np.nan

    pos: Optional[dict] = None
    trades: list[LiqTrade] = []
    returns: list[float] = []
    equity = 1.0
    equity_curve: list[float] = []

    for i in range(n):
        ts = idx[i]
        # consume any HTF A-Type events that have closed by now -> (re)arm POI
        while ev_i < len(events) and events[ev_i][0] <= ts:
            _, d, top, bot = events[ev_i]
            ev_i += 1
            if pos is None:                  # don't move the POI mid-trade
                poi_active = True; poi_dir = d
                poi_top = max(top, bot); poi_bot = min(top, bot)
                poi_born = i; poi_mitig = False; sweep_done = False
                sweep_level = np.nan; sweep_extreme = np.nan

        # update LTF confirmed micro pivots
        if np.isfinite(ph[i]):
            ltf_last_hi = ph[i]
        if np.isfinite(pl[i]):
            ltf_last_lo = pl[i]

        # engineered liquidity level (opposite micro pivot beyond the POI)
        if poi_active and not sweep_done:
            if poi_dir == 1 and np.isfinite(pl[i]) and pl[i] > poi_top:
                sweep_level = pl[i]
            if poi_dir == -1 and np.isfinite(ph[i]) and ph[i] < poi_bot:
                sweep_level = ph[i]

        # POI tap + sweep detection
        if poi_active and not poi_mitig:
            if poi_dir == 1 and l[i] <= poi_top and l[i] >= poi_bot:
                poi_mitig = True; sweep_extreme = l[i]
                if (np.isfinite(sweep_level) and l[i] < sweep_level) or np.isnan(sweep_level):
                    sweep_done = True
            if poi_dir == -1 and h[i] >= poi_bot and h[i] <= poi_top:
                poi_mitig = True; sweep_extreme = h[i]
                if (np.isfinite(sweep_level) and h[i] > sweep_level) or np.isnan(sweep_level):
                    sweep_done = True

        # expire stale POI
        if poi_active and not poi_mitig and (i - poi_born) > p.poi_expire:
            poi_active = False; poi_dir = 0

        # session filter
        lt = (ts + shift).time()
        in_l = _in_session(lt, *LOND); in_n = _in_session(lt, *NY)
        in_a = _in_session(lt, *ASIA)
        sess_ok = ((p.use_london and in_l) or (p.use_ny and in_n)) \
            and not (p.block_asia and in_a)

        cprev = c[i - 1] if i > 0 else c[i]
        oprev = o[i - 1] if i > 0 else o[i]
        # LTF CHoCH
        choch_up = (poi_mitig and poi_dir == 1 and np.isfinite(ltf_last_hi)
                    and c[i] > ltf_last_hi and cprev <= ltf_last_hi)
        choch_dn = (poi_mitig and poi_dir == -1 and np.isfinite(ltf_last_lo)
                    and c[i] < ltf_last_lo and cprev >= ltf_last_lo)
        # engulfing
        prev_body = abs(cprev - oprev); curr_body = abs(c[i] - o[i])
        bull_eng = (c[i] > o[i] and cprev < oprev and c[i] >= oprev
                    and o[i] <= cprev and curr_body >= prev_body * p.eng_body_r)
        bear_eng = (c[i] < o[i] and cprev > oprev and c[i] <= oprev
                    and o[i] >= cprev and curr_body >= prev_body * p.eng_body_r)

        long_trig = (poi_active and poi_mitig and sweep_done and poi_dir == 1
                     and choch_up and bull_eng and sess_ok)
        short_trig = (poi_active and poi_mitig and sweep_done and poi_dir == -1
                      and choch_dn and bear_eng and sess_ok)

        # ---- entry ----
        if pos is None and (long_trig or short_trig):
            side = "long" if long_trig else "short"
            entry = c[i]
            a = atr[i] if np.isfinite(atr[i]) else 0.0
            if side == "long":
                anchor = min(l[i], sweep_extreme) if np.isfinite(sweep_extreme) else l[i]
                sl = anchor - a * p.sl_buf_atr
                risk = entry - sl
            else:
                anchor = max(h[i], sweep_extreme) if np.isfinite(sweep_extreme) else h[i]
                sl = anchor + a * p.sl_buf_atr
                risk = sl - entry
            if risk > 0:
                pos = {
                    "side": side, "entry": entry, "sl": sl, "risk": risk,
                    "tp": entry + risk * p.rr_target * (1 if side == "long" else -1),
                    "be": entry + risk * p.be_at_r * (1 if side == "long" else -1),
                    "part": entry + risk * p.part_r * (1 if side == "long" else -1),
                    "be_done": False, "part_done": False,
                    "qty": 1.0, "realized_r": 0.0, "entry_ts": ts,
                }

        # ---- manage open position ----
        if pos is not None:
            side = pos["side"]; risk = pos["risk"]; entry = pos["entry"]
            sgn = 1 if side == "long" else -1
            # break-even
            if not pos["be_done"]:
                hit_be = (h[i] >= pos["be"]) if side == "long" else (l[i] <= pos["be"])
                if hit_be:
                    pos["sl"] = max(pos["sl"], entry) if side == "long" else min(pos["sl"], entry)
                    pos["be_done"] = True
            # chandelier trail on runner
            if p.trail_on and (pos["be_done"] or pos["part_done"]) \
                    and np.isfinite(catr[i]):
                if side == "long" and np.isfinite(hi_roll[i]):
                    pos["sl"] = max(pos["sl"], hi_roll[i] - catr[i] * p.chand_mul)
                elif side == "short" and np.isfinite(lo_roll[i]):
                    pos["sl"] = min(pos["sl"], lo_roll[i] + catr[i] * p.chand_mul)

            exit_all = None; reason = ""
            # stop priority
            stopped = (l[i] <= pos["sl"]) if side == "long" else (h[i] >= pos["sl"])
            if stopped:
                exit_all = pos["sl"]; reason = "stop"
            else:
                # partial at partR (one-shot)
                if not pos["part_done"]:
                    hit_part = (h[i] >= pos["part"]) if side == "long" else (l[i] <= pos["part"])
                    if hit_part:
                        frac = p.part_pct / 100.0
                        leg_r = sgn * (pos["part"] - entry) / risk
                        pos["realized_r"] += frac * leg_r
                        pos["qty"] -= frac
                        pos["part_done"] = True
                # final TP on remaining
                hit_tp = (h[i] >= pos["tp"]) if side == "long" else (l[i] <= pos["tp"])
                if hit_tp:
                    exit_all = pos["tp"]; reason = "target"

            if exit_all is not None:
                leg_r = sgn * (exit_all - entry) / risk
                total_r = pos["realized_r"] + pos["qty"] * leg_r
                ret = p.risk_pct * total_r
                equity *= (1.0 + ret)
                returns.append(ret)
                trades.append(LiqTrade(side=side, entry_ts=pos["entry_ts"],
                                       entry_px=entry, sl=pos["sl"], tp=pos["tp"],
                                       exit_ts=ts, r_multiple=total_r, reason=reason))
                pos = None
                # allow a new POI cycle once flat & previous mitigated
                if poi_active and poi_mitig:
                    poi_active = False; poi_dir = 0

        equity_curve.append(equity)

    return trades, returns, pd.Series(equity_curve, index=idx)
