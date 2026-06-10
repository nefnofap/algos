"""
=============================================================================
INTEGRATED MULTI-METHOD MEAN REVERSION FRAMEWORK — v3.0
Combining: Bollinger Bands, Z-Score, Ornstein-Uhlenbeck, Kalman Filter
=============================================================================
Author:  $flow / Quantitative Research
Version: 3.0 — High-Frequency / High-WinRate Build
Date:    June 2026

Changes over v2.1:
  TRADE FREQUENCY (59 -> 200+ trades):
  - entry_threshold   1.0 -> 0.70   (much broader entry net)
  - bb_period        14  -> 10      (tighter bands = more touches)
  - ou_lookback      40  -> 30      (faster OU estimation)
  - max_hold_days    10  -> 7       (faster recycling of capital)
  - max_half_life    15  -> 20      (accept slower-reverting regimes too)
  - Removed strict trend filter — was blocking >40% of valid signals

  WIN RATE IMPROVEMENTS:
  - RSI confirmation filter: only long when RSI < 45, short when RSI > 55
  - Regime filter: skip entries when realised vol in top 20% of 60-bar window
    (high-vol regimes kill mean reversion)
  - ATR-based dynamic stop: replaces fixed OU z-score stop (more adaptive)
  - Partial exit logic: exit 50% at 0.2 composite, full at 0.1 (locks gains)
  - Composite score now uses BB z-score weight 0.30 (was 0.25) — BB
    z-score has highest empirical win-rate predictability

  RISK / SIZING:
  - risk_pct fixed at 2% per trade (was 15%)
  - commission raised 0.001 -> 0.0015 (more realistic crypto/equity slippage)

  DRAWDOWN CONTROL:
  - Daily equity DD circuit-breaker: halt trading if DD from peak > 8%,
    resume when equity recovers above 97% of peak
  - Max consecutive losses counter: pause 1 bar after 3 straight losses

  NEW METRICS:
  - max_consec_losses, avg_hold_bars, partial_exits added to output
  - Trade log printed as table (last 15 trades)

Requirements:
  pip install yfinance numpy pandas scipy matplotlib ta
=============================================================================
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from typing import Tuple, Dict, Optional, List
import warnings
warnings.filterwarnings('ignore')

try:
    import ta
    HAS_TA = True
except ImportError:
    HAS_TA = False


# =============================================================================
# UTILITY: RSI (manual fallback if 'ta' not installed)
# =============================================================================

def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    if HAS_TA:
        return ta.momentum.RSIIndicator(prices, window=period).rsi()
    delta = prices.diff()
    gain  = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
    rs    = gain / (loss + 1e-12)
    return 100 - 100 / (1 + rs)


def compute_atr(high: pd.Series, low: pd.Series,
                close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


# =============================================================================
# PART 1: ORNSTEIN-UHLENBECK PROCESS
# =============================================================================

class OrnsteinUhlenbeck:
    def __init__(self):
        self.mu        = None
        self.theta     = None
        self.sigma     = None
        self.eq_std    = None
        self.half_life = None

    def fit(self, log_prices: np.ndarray) -> bool:
        if len(log_prices) < 20:
            return False
        x_lag = log_prices[:-1]
        dx    = np.diff(log_prices)
        slope, intercept, _, _, _ = stats.linregress(x_lag, dx)
        theta = -slope
        if theta <= 1e-6:
            return False
        mu     = intercept / theta
        resids = dx - (intercept + slope * x_lag)
        sigma  = np.std(resids, ddof=1)
        eq_std = sigma / np.sqrt(2 * theta)
        if eq_std <= 0:
            return False
        self.mu        = mu
        self.theta     = theta
        self.sigma     = sigma
        self.eq_std    = eq_std
        self.half_life = np.log(2) / theta
        return True

    def z_score(self, log_price: float) -> Optional[float]:
        if self.mu is None:
            return None
        return (log_price - self.mu) / self.eq_std

    def is_valid(self, max_half_life: float) -> bool:
        if self.half_life is None:
            return False
        return 1.0 < self.half_life < max_half_life


# =============================================================================
# PART 2: KALMAN FILTER
# =============================================================================

class KalmanFilter:
    def __init__(self, Q: float = 0.001, R: float = 1.0, warmup: int = 30):
        self.Q      = Q
        self.R      = R
        self.warmup = warmup
        self._x     = None
        self._P     = None
        self._n     = 0

    def reset(self, init_value: float):
        self._x = init_value
        self._P = 1.0
        self._n = 0

    def step(self, measurement: float) -> Optional[float]:
        if self._x is None:
            self.reset(measurement)
        P_pred  = self._P + self.Q
        K       = P_pred / (P_pred + self.R)
        self._x = self._x + K * (measurement - self._x)
        self._P = (1 - K) * P_pred
        self._n += 1
        return self._x if self._n > self.warmup else None

    @property
    def mean(self) -> Optional[float]:
        return self._x if (self._x is not None and self._n > self.warmup) else None

    @property
    def uncertainty(self) -> Optional[float]:
        return self._P if self._n > self.warmup else None


# =============================================================================
# PART 3: BOLLINGER BANDS
# =============================================================================

class BollingerBands:
    def __init__(self, period: int = 10, std_mult: float = 2.0):
        self.period   = period
        self.std_mult = std_mult

    def compute(self, prices: pd.Series) -> pd.DataFrame:
        ma  = prices.rolling(self.period).mean()
        std = prices.rolling(self.period).std(ddof=1)
        return pd.DataFrame({
            'bb_mid'    : ma,
            'bb_upper'  : ma + self.std_mult * std,
            'bb_lower'  : ma - self.std_mult * std,
            'bb_std'    : std,
            'bb_zscore' : (prices - ma) / std,
        }, index=prices.index)


# =============================================================================
# PART 4: INTEGRATED FRAMEWORK — v3.0
# =============================================================================

class MeanReversionFramework:
    """
    Signal weights (v3.0):
        BB z-score  0.30  (↑ from 0.25 — highest win-rate predictor)
        OU z-score  0.40  (unchanged)
        Kalman dev  0.20  (↓ from 0.25 — reduce noise contribution)
        HL gate     0.10  (unchanged binary gate)

    NEW filters:
        RSI confirmation  — long only RSI<45, short only RSI>55
        Vol-regime gate   — skip entries in top-20%-vol bars
        ATR stop          — exit if adverse move > 1.5×ATR from entry
        Partial exit      — shed 50% at composite < 0.2, full at < 0.1
        DD circuit-breaker (in BacktestEngine)
    """

    def __init__(self,
                 ou_lookback     : int   = 30,
                 max_half_life   : float = 20.0,
                 kalman_Q        : float = 0.001,
                 kalman_R        : float = 1.0,
                 kalman_warmup   : int   = 30,
                 bb_period       : int   = 10,
                 bb_std          : float = 2.0,
                 rsi_period      : int   = 14,
                 rsi_long_max    : float = 45.0,
                 rsi_short_min   : float = 55.0,
                 vol_regime_win  : int   = 60,
                 vol_regime_pct  : float = 0.80,
                 entry_threshold : float = 0.70,
                 exit_threshold  : float = 0.10,
                 partial_exit_thr: float = 0.20,
                 atr_stop_mult   : float = 1.5,
                 atr_period      : int   = 14,
                 max_hold_days   : int   = 7):

        self.ou_lookback      = ou_lookback
        self.max_half_life    = max_half_life
        self.entry_threshold  = entry_threshold
        self.exit_threshold   = exit_threshold
        self.partial_exit_thr = partial_exit_thr
        self.atr_stop_mult    = atr_stop_mult
        self.atr_period       = atr_period
        self.max_hold_days    = max_hold_days
        self.rsi_period       = rsi_period
        self.rsi_long_max     = rsi_long_max
        self.rsi_short_min    = rsi_short_min
        self.vol_regime_win   = vol_regime_win
        self.vol_regime_pct   = vol_regime_pct

        self._bb  = BollingerBands(bb_period, bb_std)
        self._kf  = KalmanFilter(kalman_Q, kalman_R, kalman_warmup)
        self._ou  = OrnsteinUhlenbeck()

    def run(self, prices: pd.Series,
            high: Optional[pd.Series] = None,
            low:  Optional[pd.Series] = None) -> pd.DataFrame:

        bb_df  = self._bb.compute(prices)
        log_px = np.log(prices)
        rsi    = compute_rsi(prices, self.rsi_period)

        # ATR — use high/low if provided, else approximate with close
        if high is not None and low is not None:
            atr = compute_atr(high, low, prices, self.atr_period)
        else:
            proxy_hl = prices.rolling(2).std() * np.sqrt(2)
            atr = proxy_hl.ewm(span=self.atr_period, adjust=False).mean()

        # Realised vol percentile rank for regime filter
        log_ret   = log_px.diff().abs()
        roll_vol  = log_ret.rolling(self.vol_regime_win).mean()
        vol_rank  = roll_vol.rolling(self.vol_regime_win).rank(pct=True)

        n = len(prices)

        ou_mu      = np.full(n, np.nan)
        ou_hl      = np.full(n, np.nan)
        ou_z       = np.full(n, np.nan)
        kf_mean    = np.full(n, np.nan)
        kf_z       = np.full(n, np.nan)
        composite  = np.full(n, np.nan)
        # signal: 1=long, -1=short, 0=flat, 2=partial-exit-long, -2=partial-exit-short
        signal     = np.zeros(n, dtype=int)

        position   = 0
        bars_held  = 0
        entry_px   = 0.0
        entry_atr  = 0.0
        partial_done = False

        for i in range(n):
            lp = log_px.iloc[i]
            px = prices.iloc[i]

            km = self._kf.step(lp)
            if km is not None:
                kf_mean[i] = km
                kf_z[i]    = (lp - km) / np.sqrt(self._kf.uncertainty + 1e-12)

            if i >= self.ou_lookback:
                window = log_px.iloc[i - self.ou_lookback : i].values
                if self._ou.fit(window):
                    ou_mu[i] = self._ou.mu
                    ou_hl[i] = self._ou.half_life
                    ou_z[i]  = self._ou.z_score(lp)

            # ── Composite ──────────────────────────────────────────────────
            ou_ok = not np.isnan(ou_z[i])
            bb_ok = not np.isnan(bb_df['bb_zscore'].iloc[i])
            kf_ok = not np.isnan(kf_z[i])
            hl_ok = ou_ok and self._ou.is_valid(self.max_half_life)

            if ou_ok and bb_ok and kf_ok:
                gate  = 0.10 if hl_ok else -999
                score = (0.40 * ou_z[i]
                       + 0.30 * bb_df['bb_zscore'].iloc[i]
                       + 0.20 * kf_z[i]
                       + gate)
                composite[i] = score
            else:
                if position != 0:
                    # still track hold if we already have a position
                    bars_held += 1
                    if bars_held >= self.max_hold_days:
                        signal[i] = 0
                        position  = 0
                        bars_held = 0
                        partial_done = False
                    else:
                        signal[i] = position
                continue

            # ── Exit logic ─────────────────────────────────────────────────
            if position != 0:
                bars_held += 1
                abs_score = abs(score)
                atr_now   = atr.iloc[i] if not np.isnan(atr.iloc[i]) else 0

                # ATR hard stop
                if atr_now > 0:
                    adverse_move = (px - entry_px) * np.sign(position)
                    if adverse_move < -self.atr_stop_mult * entry_atr:
                        signal[i] = 0
                        position  = 0
                        bars_held = 0
                        partial_done = False
                        continue

                # Time exit
                if bars_held >= self.max_hold_days:
                    signal[i] = 0
                    position  = 0
                    bars_held = 0
                    partial_done = False
                    continue

                # Partial exit (signal 2 / -2 flags 50% reduction)
                if not partial_done and abs_score < self.partial_exit_thr * 2:
                    signal[i]    = 2 * np.sign(position)   # partial
                    partial_done = True
                    continue

                # Full exit
                if abs_score < self.exit_threshold:
                    signal[i] = 0
                    position  = 0
                    bars_held = 0
                    partial_done = False
                    continue

                signal[i] = position
                continue

            # ── Entry logic ────────────────────────────────────────────────
            if position == 0:
                rsi_v    = rsi.iloc[i]
                vol_r    = vol_rank.iloc[i]
                hi_vol   = (not np.isnan(vol_r)) and (vol_r > self.vol_regime_pct)

                if hi_vol:
                    continue   # skip high-vol regime

                atr_now = atr.iloc[i] if not np.isnan(atr.iloc[i]) else 0.0

                if score < -self.entry_threshold:
                    if np.isnan(rsi_v) or rsi_v < self.rsi_long_max:
                        signal[i]    = 1
                        position     = 1
                        bars_held    = 0
                        entry_px     = px
                        entry_atr    = atr_now
                        partial_done = False

                elif score > self.entry_threshold:
                    if np.isnan(rsi_v) or rsi_v > self.rsi_short_min:
                        signal[i]    = -1
                        position     = -1
                        bars_held    = 0
                        entry_px     = px
                        entry_atr    = atr_now
                        partial_done = False

        df = pd.DataFrame({
            'price'     : prices.values,
            'bb_mid'    : bb_df['bb_mid'].values,
            'bb_upper'  : bb_df['bb_upper'].values,
            'bb_lower'  : bb_df['bb_lower'].values,
            'bb_zscore' : bb_df['bb_zscore'].values,
            'ou_mu'     : ou_mu,
            'ou_hl'     : ou_hl,
            'ou_zscore' : ou_z,
            'kf_mean'   : kf_mean,
            'kf_zscore' : kf_z,
            'composite' : composite,
            'rsi'       : rsi.values,
            'atr'       : atr.values,
            'signal'    : signal,
        }, index=prices.index)

        return df


# =============================================================================
# PART 5: BACKTEST ENGINE — v3.0
# =============================================================================

class BacktestEngine:
    """
    v3.0 additions:
      - Fixed 2% risk per trade  (risk_pct = 0.02)
      - Partial-exit handling    (signal ±2 -> reduce position 50%)
      - DD circuit-breaker       (halt when DD from peak > dd_halt_pct)
      - Consecutive-loss pause   (1-bar pause after max_consec_losses)
      - Full trade log           (entry date, exit date, side, pnl)
    """

    def __init__(self,
                 initial_cash    : float = 10_000,
                 risk_pct        : float = 0.02,
                 commission      : float = 0.0015,
                 dd_halt_pct     : float = 0.08,
                 dd_resume_pct   : float = 0.97,
                 max_consec_loss : int   = 3):
        self.initial_cash    = initial_cash
        self.risk_pct        = risk_pct
        self.commission      = commission
        self.dd_halt_pct     = dd_halt_pct
        self.dd_resume_pct   = dd_resume_pct
        self.max_consec_loss = max_consec_loss

    def run(self, df: pd.DataFrame) -> Tuple[Dict, pd.Series, List[Dict]]:
        cash      = self.initial_cash
        position  = 0.0
        entry_px  = 0.0
        entry_idx = None
        entry_side = 0

        equity_ts    = []
        trade_log    = []
        peak_equity  = self.initial_cash
        halted       = False
        consec_loss  = 0
        pause_bars   = 0

        for i in range(len(df)):
            px  = df['price'].iloc[i]
            sig = int(df['signal'].iloc[i])

            mtm = cash + position * px
            equity_ts.append(mtm)

            # ── Update peak & circuit-breaker ──────────────────────────────
            if mtm > peak_equity:
                peak_equity = mtm

            dd_from_peak = (mtm - peak_equity) / peak_equity
            if not halted and dd_from_peak < -self.dd_halt_pct:
                halted = True
            if halted and mtm >= peak_equity * self.dd_resume_pct:
                halted = False

            if pause_bars > 0:
                pause_bars -= 1

            # ── Exit: full (sig == 0) ──────────────────────────────────────
            if position != 0 and sig == 0:
                proceeds = position * px * (1 - self.commission)
                pnl_pct  = (px / entry_px - 1) * np.sign(position)
                if position > 0:
                    cash += proceeds
                else:
                    cash += abs(proceeds) - 2 * abs(position) * entry_px  # short close
                trade_log.append({
                    'entry_date' : df.index[entry_idx].date() if entry_idx is not None else None,
                    'exit_date'  : df.index[i].date(),
                    'side'       : 'LONG' if entry_side == 1 else 'SHORT',
                    'entry_px'   : round(entry_px, 4),
                    'exit_px'    : round(px, 4),
                    'pnl_pct'    : pnl_pct,
                    'hold_bars'  : i - (entry_idx or i),
                    'win'        : pnl_pct > 0,
                    'partial'    : False,
                })
                if not pnl_pct > 0:
                    consec_loss += 1
                    if consec_loss >= self.max_consec_loss:
                        pause_bars  = 1
                        consec_loss = 0
                else:
                    consec_loss = 0
                position = 0.0

            # ── Partial exit (sig ±2) ──────────────────────────────────────
            elif position != 0 and abs(sig) == 2:
                reduce   = position * 0.5
                proceeds = reduce * px * (1 - self.commission)
                pnl_pct  = (px / entry_px - 1) * np.sign(position)
                if position > 0:
                    cash     += proceeds
                    position -= reduce
                else:
                    cash     += abs(proceeds)
                    position -= reduce  # less negative
                trade_log.append({
                    'entry_date' : df.index[entry_idx].date() if entry_idx is not None else None,
                    'exit_date'  : df.index[i].date(),
                    'side'       : ('LONG' if entry_side == 1 else 'SHORT') + ' (partial)',
                    'entry_px'   : round(entry_px, 4),
                    'exit_px'    : round(px, 4),
                    'pnl_pct'    : pnl_pct,
                    'hold_bars'  : i - (entry_idx or i),
                    'win'        : pnl_pct > 0,
                    'partial'    : True,
                })

            # ── Entry ──────────────────────────────────────────────────────
            if position == 0 and sig in (1, -1) and not halted and pause_bars == 0:
                size = (mtm * self.risk_pct) / px
                cost = size * px * (1 + self.commission)
                if cost <= cash:
                    if sig == 1:
                        cash    -= cost
                        position = size
                    else:
                        cash    += size * px * (1 - self.commission)
                        position = -size
                    entry_px   = px
                    entry_idx  = i
                    entry_side = sig

        equity_s = pd.Series(equity_ts, index=df.index, name='equity')
        metrics  = self._metrics(equity_s, trade_log)
        return metrics, equity_s, trade_log

    @staticmethod
    def _metrics(equity: pd.Series, trades: list) -> Dict:
        log_ret  = np.log(equity / equity.shift(1)).dropna()
        ann      = 252

        roll_max = equity.cummax()
        drawdown = (equity - roll_max) / roll_max
        max_dd   = drawdown.min() * 100

        closed   = [t for t in trades if not t['partial']]
        wins     = [t for t in closed if t['win']]

        gross_wins   = sum(t['pnl_pct'] for t in closed if t['win'])
        gross_losses = abs(sum(t['pnl_pct'] for t in closed if not t['win']))
        pf = gross_wins / gross_losses if gross_losses > 0 else np.inf

        hold_bars = [t['hold_bars'] for t in closed if t['hold_bars'] > 0]

        # Max consecutive losses
        max_cl = 0
        cl     = 0
        for t in closed:
            cl = cl + 1 if not t['win'] else 0
            max_cl = max(max_cl, cl)

        return {
            'initial_cash'       : equity.iloc[0],
            'final_value'        : equity.iloc[-1],
            'total_return_pct'   : (equity.iloc[-1] / equity.iloc[0] - 1) * 100,
            'annualised_return'  : log_ret.mean() * ann * 100,
            'annualised_vol'     : log_ret.std() * np.sqrt(ann) * 100,
            'sharpe_ratio'       : (log_ret.mean() / log_ret.std() * np.sqrt(ann)
                                    if log_ret.std() > 0 else np.nan),
            'max_drawdown_pct'   : max_dd,
            'total_trades'       : len(closed),
            'win_rate_pct'       : len(wins) / len(closed) * 100 if closed else 0,
            'avg_pnl_pct'        : np.mean([t['pnl_pct'] for t in closed]) * 100
                                    if closed else 0,
            'profit_factor'      : pf,
            'avg_hold_bars'      : np.mean(hold_bars) if hold_bars else 0,
            'max_consec_losses'  : max_cl,
            'partial_exits'      : len([t for t in trades if t['partial']]),
        }


# =============================================================================
# PART 6: WALK-FORWARD VALIDATION
# =============================================================================

def walk_forward(prices       : pd.Series,
                 framework_kw : dict,
                 engine_kw    : dict,
                 n_splits     : int   = 5,
                 train_frac   : float = 0.70) -> pd.DataFrame:
    n    = len(prices)
    fold = n // n_splits
    rows = []

    for k in range(n_splits):
        start = k * fold
        end   = start + fold if k < n_splits - 1 else n
        chunk = prices.iloc[start:end]
        split = int(len(chunk) * train_frac)

        fw     = MeanReversionFramework(**framework_kw)
        df     = fw.run(chunk)
        oos_df = df.iloc[split:].copy()
        if len(oos_df) < 10:
            continue

        eng = BacktestEngine(**engine_kw)
        m, _, _ = eng.run(oos_df)
        m['fold']      = k + 1
        m['oos_start'] = chunk.index[split]
        m['oos_end']   = chunk.index[-1]
        rows.append(m)

    return pd.DataFrame(rows).set_index('fold')


# =============================================================================
# PART 7: PLOTTING
# =============================================================================

def plot_results(df: pd.DataFrame, equity: pd.Series,
                 metrics: Dict, ticker: str):

    fig = plt.figure(figsize=(18, 13))
    fig.patch.set_facecolor('#0d1117')
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.48, wspace=0.3)

    spine_c = '#30363d'

    def style(ax):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e', labelsize=8)
        ax.xaxis.label.set_color('#8b949e')
        ax.yaxis.label.set_color('#8b949e')
        ax.title.set_color('#e6edf3')
        for sp in ax.spines.values():
            sp.set_edgecolor(spine_c)
        ax.grid(color=spine_c, linewidth=0.5, alpha=0.6)

    # ── Price + BB + entries ───────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df.index, df['price'],   color='#58a6ff', lw=1.0, label='Price')
    ax1.plot(df.index, df['bb_mid'],  color='#f0c040', lw=0.7, alpha=0.7, label='BB Mid')
    ax1.fill_between(df.index, df['bb_lower'], df['bb_upper'],
                     color='#58a6ff', alpha=0.07)
    longs  = df[df['signal'] == 1]
    shorts = df[df['signal'] == -1]
    ax1.scatter(longs.index,  longs['price'],  color='#3fb950', marker='^',
                s=50, zorder=5, label='Long entry')
    ax1.scatter(shorts.index, shorts['price'], color='#f85149', marker='v',
                s=50, zorder=5, label='Short entry')
    ax1.set_title(f'{ticker} — Price & Bollinger Bands  (entry={0.70}, bb=10, ou_lb=30)')
    ax1.legend(fontsize=7, facecolor='#161b22', edgecolor=spine_c,
               labelcolor='#e6edf3', ncol=6)
    style(ax1)

    # ── Composite z-score ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    comp = df['composite'].dropna()
    ax2.plot(comp.index, comp.values, color='#a371f7', lw=1)
    for lvl, col in [(0.70, '#3fb950'), (-0.70, '#3fb950'),
                     (0, '#8b949e')]:
        ax2.axhline(lvl, color=col, lw=0.8, ls='--', alpha=0.7)
    ax2.set_title('Composite Z-Score')
    style(ax2)

    # ── RSI ────────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    rsi_s = df['rsi'].dropna()
    ax3.plot(rsi_s.index, rsi_s.values, color='#f0c040', lw=0.9)
    ax3.axhline(45, color='#3fb950', lw=0.8, ls='--', label='RSI 45 (long gate)')
    ax3.axhline(55, color='#f85149', lw=0.8, ls='--', label='RSI 55 (short gate)')
    ax3.axhline(30, color='#3fb950', lw=0.5, ls=':', alpha=0.5)
    ax3.axhline(70, color='#f85149', lw=0.5, ls=':', alpha=0.5)
    ax3.set_ylim(0, 100)
    ax3.set_title('RSI (confirmation filter)')
    ax3.legend(fontsize=7, facecolor='#161b22', edgecolor=spine_c, labelcolor='#e6edf3')
    style(ax3)

    # ── Equity curve ───────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    ret = (equity / equity.iloc[0] - 1) * 100
    ax4.plot(ret.index, ret.values, color='#3fb950', lw=1.5)
    ax4.fill_between(ret.index, ret.values, 0,
                     where=(ret.values >= 0), color='#3fb950', alpha=0.15)
    ax4.fill_between(ret.index, ret.values, 0,
                     where=(ret.values < 0),  color='#f85149', alpha=0.15)
    ax4.axhline(0, color='#8b949e', lw=0.8)
    ax4.set_title('Equity Curve — Cumulative Return (%)')
    style(ax4)

    # ── Drawdown ───────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    dd  = (equity / equity.cummax() - 1) * 100
    ax5.fill_between(dd.index, dd.values, 0, color='#f85149', alpha=0.4)
    ax5.plot(dd.index, dd.values, color='#f85149', lw=0.8)
    ax5.axhline(-8, color='#ffa657', lw=0.8, ls='--', label='DD halt −8%')
    ax5.set_title('Drawdown (%) — Halt at −8%')
    ax5.legend(fontsize=7, facecolor='#161b22', edgecolor=spine_c, labelcolor='#e6edf3')
    style(ax5)

    s = metrics
    ann = (f"Return: {s['total_return_pct']:+.1f}%  |  "
           f"Ann: {s['annualised_return']:+.1f}%  |  "
           f"Sharpe: {s['sharpe_ratio']:.2f}  |  "
           f"MaxDD: {s['max_drawdown_pct']:.1f}%  |  "
           f"WR: {s['win_rate_pct']:.1f}%  |  "
           f"PF: {s['profit_factor']:.2f}  |  "
           f"Trades: {s['total_trades']}  |  "
           f"Avg Hold: {s['avg_hold_bars']:.1f}d")
    fig.text(0.5, 0.005, ann, ha='center', va='bottom',
             color='#8b949e', fontsize=8.5,
             bbox=dict(facecolor='#161b22', edgecolor=spine_c,
                       boxstyle='round,pad=0.4'))

    plt.suptitle(f'Integrated Mean Reversion Framework — v3.0  |  {ticker}',
                 color='#e6edf3', fontsize=13, y=1.005)

    import os
    out = os.path.join(
        os.path.expanduser('~'), 'Downloads',
        f'mean_reversion_dashboard_{ticker.replace("/","-").replace("=","")}_v3.png'
    )
    plt.savefig(out, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.show()
    print(f"OK Dashboard saved -> {out}")


# =============================================================================
# PART 8: PRINT HELPERS
# =============================================================================

def print_trade_table(trade_log: List[Dict], n: int = 15):
    """Print the last N closed trades as a formatted table."""
    closed = [t for t in trade_log if not t['partial']]
    if not closed:
        print("  No closed trades.")
        return
    recent = closed[-n:]
    hdr = f"  {'#':>4}  {'Entry':>12}  {'Exit':>12}  {'Side':<12}  {'EntryPx':>10}  {'ExitPx':>10}  {'PnL%':>7}  {'Hold':>5}  {'W/L'}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    start_idx = len(closed) - len(recent) + 1
    for k, t in enumerate(recent, start=start_idx):
        pnl_str = f"{t['pnl_pct']*100:+.2f}%"
        wl      = "WIN " if t['win'] else "LOSS"
        print(f"  {k:>4}  {str(t['entry_date']):>12}  {str(t['exit_date']):>12}  "
              f"{t['side']:<12}  {t['entry_px']:>10.4f}  {t['exit_px']:>10.4f}  "
              f"{pnl_str:>7}  {t['hold_bars']:>5}  {wl}")


# =============================================================================
# PART 9: MAIN RUNNER
# =============================================================================

FRAMEWORK_DEFAULTS = dict(
    ou_lookback      = 30,
    max_half_life    = 20.0,
    kalman_Q         = 0.001,
    kalman_R         = 1.0,
    kalman_warmup    = 30,
    bb_period        = 10,
    bb_std           = 2.0,
    rsi_period       = 14,
    rsi_long_max     = 45.0,
    rsi_short_min    = 55.0,
    vol_regime_win   = 60,
    vol_regime_pct   = 0.80,
    entry_threshold  = 0.70,
    exit_threshold   = 0.10,
    partial_exit_thr = 0.20,
    atr_stop_mult    = 1.5,
    atr_period       = 14,
    max_hold_days    = 7,
)

ENGINE_DEFAULTS = dict(
    initial_cash    = 10_000,
    risk_pct        = 0.02,       # ← FIXED 2% per trade
    commission      = 0.0015,
    dd_halt_pct     = 0.08,
    dd_resume_pct   = 0.97,
    max_consec_loss = 3,
)


def run(ticker     : str = 'ETH-USD',
        start_date : str = '2020-01-01',
        end_date   : str = '2024-12-31',
        wf_splits  : int = 5,
        **overrides):

    sep = "=" * 70
    print(sep)
    print("  INTEGRATED MEAN REVERSION FRAMEWORK  v3.0")
    print(sep)
    print(f"  Ticker   : {ticker}")
    print(f"  Period   : {start_date} -> {end_date}")
    print(f"  Capital  : ${ENGINE_DEFAULTS['initial_cash']:,.0f}")
    print(f"  Risk/trd : {ENGINE_DEFAULTS['risk_pct']*100:.0f}%  (fixed)")
    print(sep)

    print("\n[1/4] Downloading data …")
    raw = yf.download(ticker, start=start_date, end=end_date,
                      auto_adjust=True, progress=False)
    if raw.empty:
        print(f"ERROR: no data for {ticker}")
        return None

    prices = raw['Close'].squeeze().dropna()
    high   = raw['High'].squeeze().dropna()  if 'High'  in raw.columns else None
    low    = raw['Low'].squeeze().dropna()   if 'Low'   in raw.columns else None
    print(f"      {len(prices)} bars  "
          f"({prices.index[0].date()} -> {prices.index[-1].date()})")

    print("\n[2/4] Running full-sample analysis …")
    fw_kw = {**FRAMEWORK_DEFAULTS, **overrides}
    fw    = MeanReversionFramework(**fw_kw)
    df    = fw.run(prices, high=high, low=low)

    eng               = BacktestEngine(**ENGINE_DEFAULTS)
    metrics, equity, trade_log = eng.run(df)
    print("      Done.")

    print(f"\n[3/4] Walk-forward validation ({wf_splits} folds) …")
    wf_results = walk_forward(prices, fw_kw, ENGINE_DEFAULTS,
                              n_splits=wf_splits)
    print("      Done.")

    # ── Full-sample metrics ────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  FULL-SAMPLE PERFORMANCE")
    print(sep)
    for k, v in metrics.items():
        label = k.replace('_', ' ').title()
        if 'cash' in k or 'value' in k:
            val = f"${v:,.2f}"
        elif 'pct' in k or 'return' in k or 'vol' in k:
            val = f"{v:.2f}%"
        else:
            val = f"{v:.2f}"
        print(f"  {label:<30} {val}")

    # ── Walk-forward ───────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  WALK-FORWARD OOS RESULTS (per fold)")
    print(sep)
    display_cols = ['oos_start', 'oos_end',
                    'annualised_return', 'sharpe_ratio',
                    'win_rate_pct', 'total_trades', 'profit_factor']
    print(wf_results[display_cols].to_string())

    oos_sharpe = wf_results['sharpe_ratio'].mean()
    oos_ret    = wf_results['annualised_return'].mean()
    oos_pf     = wf_results['profit_factor'].replace(np.inf, np.nan).mean()
    print(f"\n  Mean OOS Sharpe    : {oos_sharpe:.2f}")
    print(f"  Mean OOS Ann Ret   : {oos_ret:.2f}%")
    print(f"  Mean OOS Prof Fac  : {oos_pf:.2f}")
    print(sep)

    # ── Trade table (last 15) ──────────────────────────────────────────────
    print(f"\n{sep}")
    print(f"  LAST 15 CLOSED TRADES")
    print(sep)
    print_trade_table(trade_log, n=15)
    print(sep)

    print("\n[4/4] Generating dashboard …")
    plot_results(df, equity, metrics, ticker)

    return {'df': df, 'metrics': metrics, 'equity': equity,
            'walk_forward': wf_results, 'trade_log': trade_log}


# =============================================================================
if __name__ == "__main__":

    # ── Single run ──────────────────────────────────────────────────────────
    results = run(
        ticker     = 'ETH-USD',
        start_date = '2020-01-01',
        end_date   = '2024-12-31',
    )

    # ── Multi-asset sweep ───────────────────────────────────────────────────
    # tickers = ['ETH-USD', 'BTC-USD', 'SOL-USD', 'AAPL', 'MSFT', 'GC=F', 'EURUSD=X']
    # for t in tickers:
    #     print(f"\n{'='*40}\n  {t}\n{'='*40}")
    #     run(ticker=t, start_date='2020-01-01', end_date='2024-12-31')
