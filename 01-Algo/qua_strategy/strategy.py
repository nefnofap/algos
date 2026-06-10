"""Python port of qml_strategy.pine (Quasimodo / QML + MPL institutional model).

Faithful to the Pine *logic* (see the original in ``qml_strategy.pine`` in this
folder), bar-walked over a single-timeframe OHLCV frame. Differences from Pine,
made explicit so results are interpreted correctly:

  * **Sizing.** Pine uses ``percent_of_equity = 1`` (1% *notional*). Here each
    trade risks ``risk_pct`` of equity (default 1%), qty = risk/stop-distance, so
    a trade's return on equity is ``risk_pct * R``. This matches the project's
    "1%/trade risk" framing and makes return%/Sharpe meaningful.
  * **Fills.** A pending limit entry fills when price trades through it; SL/TP are
    checked per bar with **stop-priority** when both are touched in one bar
    (conservative). Intrabar path is not modelled (no tick data).
  * **Costs.** Commission/slippage omitted in this first pass (Pine had 0.02%/side).

State variables map 1:1 to the Pine ``var`` block: swing arrays, ``trendBias``,
sweep context, neckline, order block, armed setup. The optional HTF EMA filter is
off by default, matching the Pine default ``useHTF = false``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import smc


@dataclass
class QMLParams:
    piv_left: int = 5
    piv_right: int = 5
    use_sow: bool = True
    sow_bars: int = 5
    sow_wick: float = 0.55
    use_fvg: bool = True
    fvg_atr_mul: float = 0.10
    entry_mode: str = "QML"        # "QML" or "EQ" (50% OB equilibrium)
    sl_atr_mul: float = 0.25
    be_rr: float = 1.0
    zone_ttl: int = 80
    atr_period: int = 14
    risk_pct: float = 0.01


@dataclass
class QMLTrade:
    side: str
    entry_ts: pd.Timestamp
    entry_px: float
    sl: float
    tp: float
    exit_ts: Optional[pd.Timestamp] = None
    exit_px: float = float("nan")
    exit_reason: str = ""
    r_multiple: float = 0.0


def backtest(df: pd.DataFrame, p: QMLParams = QMLParams()):
    """Run the QML strategy over ``df`` (lowercase OHLCV, DatetimeIndex).

    Returns ``(trades, returns, equity)`` where ``returns`` is the per-trade
    fractional return on equity and ``equity`` is the compounded curve.
    """
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    idx = df.index
    n = len(df)

    ph = smc.pivot_high(h, p.piv_left, p.piv_right)
    pl = smc.pivot_low(l, p.piv_left, p.piv_right)
    atr = smc.atr(h, l, c, p.atr_period)
    sow = smc.sma(smc.wick_ratio(o, h, l, c), p.sow_bars)
    fvgs = smc.fair_value_gaps(h, l, atr, p.fvg_atr_mul)

    # Swing arrays (newest first), holding (price, bar_index_of_pivot).
    swHi: list[float] = []
    swHiX: list[int] = []
    swLo: list[float] = []
    swLoX: list[int] = []

    trend_bias = 0

    # Sweep / QML context
    sweepUpHi = qmlShortLv = np.nan
    qmlShortX = -1
    sweepDnLo = qmlLongLv = np.nan
    qmlLongX = -1

    last_bear_fvg: Optional[smc.FVG] = None
    last_bull_fvg: Optional[smc.FVG] = None

    # Pending order + open position state
    pending: Optional[dict] = None      # {'side','entry','sl','tp','armed_bar'}
    pos: Optional[dict] = None          # {'side','entry','sl','tp','risk','be_done'}

    trades: list[QMLTrade] = []
    returns: list[float] = []
    equity = 1.0
    equity_curve: list[float] = []

    def _ext_liq_low():
        if not swLo:
            return np.nan
        return swLo[min(len(swLo) - 1, 3)]

    def _ext_liq_high():
        if not swHi:
            return np.nan
        return swHi[min(len(swHi) - 1, 3)]

    def _find_ob(bullish: bool, i: int):
        """Last opposite-color candle within 30 bars back (Pine f_findOB_*)."""
        for k in range(1, 31):
            j = i - k
            if j < 0:
                break
            up = c[j] > o[j]
            if (bullish and up) or (not bullish and not up):
                return h[j], l[j]
        return np.nan, np.nan

    pr = p.piv_right
    for i in range(n):
        # --- 1. update swing arrays from confirmed pivots ------------------
        if np.isfinite(ph[i]):
            swHi.insert(0, ph[i]); swHiX.insert(0, i - pr)
            if len(swHi) > 10:
                swHi.pop(); swHiX.pop()
        if np.isfinite(pl[i]):
            swLo.insert(0, pl[i]); swLoX.insert(0, i - pr)
            if len(swLo) > 10:
                swLo.pop(); swLoX.pop()

        lastHi = swHi[0] if swHi else np.nan
        prevHi = swHi[1] if len(swHi) > 1 else np.nan
        prevHiX = swHiX[1] if len(swHiX) > 1 else -1
        lastLo = swLo[0] if swLo else np.nan
        prevLo = swLo[1] if len(swLo) > 1 else np.nan
        prevLoX = swLoX[1] if len(swLoX) > 1 else -1

        # roll FVG memory
        if fvgs[i] is not None:
            if fvgs[i].bullish:
                last_bull_fvg = fvgs[i]
            else:
                last_bear_fvg = fvgs[i]

        cprev = c[i - 1] if i > 0 else c[i]
        sow_ok = (not p.use_sow) or (np.isfinite(sow[i]) and sow[i] >= p.sow_wick)

        # --- 2. BOS / trend bias ------------------------------------------
        if np.isfinite(lastHi) and c[i] > lastHi and cprev <= lastHi:
            trend_bias = 1
        if np.isfinite(lastLo) and c[i] < lastLo and cprev >= lastLo:
            trend_bias = -1

        # --- 3. final liquidity sweep -------------------------------------
        sweepUp = np.isfinite(prevHi) and h[i] > prevHi and c[i] < prevHi
        sweepDn = np.isfinite(prevLo) and l[i] < prevLo and c[i] > prevLo
        if sweepUp and trend_bias == 1 and sow_ok:
            sweepUpHi = h[i]; qmlShortLv = prevHi; qmlShortX = prevHiX
        if sweepDn and trend_bias == -1 and sow_ok:
            sweepDnLo = l[i]; qmlLongLv = prevLo; qmlLongX = prevLoX

        # --- 4. neckline (internal extreme since QML bar) -----------------
        # NB: the Pine source computes ta.lowest(low, len) *including the current
        # bar*, which makes `close < neckline` impossible (close >= current low >=
        # lowest) — its CHoCH path never fires. We exclude the current bar so the
        # break is against the *established* internal extreme, matching the stated
        # intent ("break the most recent internal LOW between QML and the sweep").
        # The QML context is then consumed so each sweep arms at most one setup.
        choch_short = choch_long = False
        if qmlShortX >= 0 and i > qmlShortX + 1:
            neckline = np.min(l[qmlShortX + 1:i])
            if c[i] < neckline and np.isfinite(qmlShortLv):
                choch_short = True
                qmlShortX = -1
        if qmlLongX >= 0 and i > qmlLongX + 1:
            neckline = np.max(h[qmlLongX + 1:i])
            if c[i] > neckline and np.isfinite(qmlLongLv):
                choch_long = True
                qmlLongX = -1

        # --- 5. order block + FVG confluence + arm ------------------------
        if choch_short:
            obHi, obLo = _find_ob(bullish=True, i=i)
            fvg_ok = (not p.use_fvg) or (
                last_bear_fvg is not None and np.isfinite(obHi)
                and smc.overlap(last_bear_fvg.top, last_bear_fvg.bot, obHi, obLo))
            if fvg_ok:
                entry = qmlShortLv if p.entry_mode == "QML" else (obHi + obLo) / 2
                sl = sweepUpHi + atr[i] * p.sl_atr_mul
                tp = _ext_liq_low()
                if np.isfinite(entry) and np.isfinite(sl) and np.isfinite(tp) \
                        and sl > entry and tp < entry:
                    pending = {"side": "short", "entry": entry, "sl": sl,
                               "tp": tp, "armed_bar": i}

        if choch_long:
            obHi, obLo = _find_ob(bullish=False, i=i)
            fvg_ok = (not p.use_fvg) or (
                last_bull_fvg is not None and np.isfinite(obHi)
                and smc.overlap(last_bull_fvg.top, last_bull_fvg.bot, obHi, obLo))
            if fvg_ok:
                entry = qmlLongLv if p.entry_mode == "QML" else (obHi + obLo) / 2
                sl = sweepDnLo - atr[i] * p.sl_atr_mul
                tp = _ext_liq_high()
                if np.isfinite(entry) and np.isfinite(sl) and np.isfinite(tp) \
                        and sl < entry and tp > entry:
                    pending = {"side": "long", "entry": entry, "sl": sl,
                               "tp": tp, "armed_bar": i}

        # disarm stale pending
        if pending is not None and (i - pending["armed_bar"]) > p.zone_ttl:
            pending = None

        # --- 6. fill pending limit when flat ------------------------------
        if pos is None and pending is not None:
            s = pending
            filled = (s["side"] == "short" and h[i] >= s["entry"]) or \
                     (s["side"] == "long" and l[i] <= s["entry"])
            if filled:
                risk = abs(s["entry"] - s["sl"])
                pos = {"side": s["side"], "entry": s["entry"], "sl": s["sl"],
                       "tp": s["tp"], "risk": risk, "be_done": False,
                       "entry_ts": idx[i]}
                pending = None

        # --- 7. manage open position --------------------------------------
        if pos is not None:
            side = pos["side"]
            risk = pos["risk"]
            exit_px = None
            reason = ""
            if side == "short":
                # break-even shift
                if p.be_rr > 0 and not pos["be_done"] and \
                        (pos["entry"] - c[i]) >= p.be_rr * risk:
                    pos["sl"] = min(pos["sl"], pos["entry"]); pos["be_done"] = True
                if h[i] >= pos["sl"]:
                    exit_px, reason = pos["sl"], "stop"
                elif l[i] <= pos["tp"]:
                    exit_px, reason = pos["tp"], "target"
            else:
                if p.be_rr > 0 and not pos["be_done"] and \
                        (c[i] - pos["entry"]) >= p.be_rr * risk:
                    pos["sl"] = max(pos["sl"], pos["entry"]); pos["be_done"] = True
                if l[i] <= pos["sl"]:
                    exit_px, reason = pos["sl"], "stop"
                elif h[i] >= pos["tp"]:
                    exit_px, reason = pos["tp"], "target"

            if exit_px is not None:
                if side == "short":
                    r_mult = (pos["entry"] - exit_px) / risk if risk > 0 else 0.0
                else:
                    r_mult = (exit_px - pos["entry"]) / risk if risk > 0 else 0.0
                ret = p.risk_pct * r_mult
                equity *= (1.0 + ret)
                returns.append(ret)
                trades.append(QMLTrade(
                    side=side, entry_ts=pos["entry_ts"], entry_px=pos["entry"],
                    sl=pos["sl"], tp=pos["tp"], exit_ts=idx[i], exit_px=exit_px,
                    exit_reason=reason, r_multiple=r_mult))
                pos = None

        equity_curve.append(equity)

    return trades, returns, pd.Series(equity_curve, index=idx)
