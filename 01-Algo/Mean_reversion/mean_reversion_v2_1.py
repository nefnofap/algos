"""
=============================================================================
INTEGRATED MULTI-METHOD MEAN REVERSION FRAMEWORK — v2.1 (Tuned)
Combining: Bollinger Bands, Z-Score, Ornstein-Uhlenbeck, Kalman Filter
=============================================================================
Author:  $flow / Quantitative Research
Version: 2.1 — Tuned Production Build
Date:    June 2026

Changes over v2.0:
  - entry_threshold lowered 1.5 -> 1.0  (~2x more signals)
  - exit_threshold  lowered 0.5 -> 0.3  (exits faster, frees capital)
  - risk_pct raised 5% -> 15% per trade
  - ou_lookback  shortened 60 -> 40     (more responsive)
  - bb_period    shortened 20 -> 14     (catches shorter cycles)
  - max_half_life tightened 20 -> 15    (only faster-reverting regimes)
  - max_hold_days tightened 15 -> 10
  - Added profit_factor to BacktestEngine metrics
  - Multi-asset runner in __main__

Requirements:
  pip install yfinance numpy pandas scipy matplotlib
=============================================================================
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# PART 1: ORNSTEIN-UHLENBECK PROCESS
# =============================================================================

class OrnsteinUhlenbeck:
    """
    Ornstein-Uhlenbeck Mean-Reverting Process

    SDE:  dX_t = θ(μ - X_t)dt + σ dW_t

    Parameters estimated via OLS on the discrete AR(1) form:
        ΔX = α + β·X_lag + ε
        θ  = -β          (speed of reversion)
        μ  = α / θ       (long-term mean)
        σ  = std(ε)      (instantaneous volatility)
    """

    def __init__(self):
        self.mu     = None
        self.theta  = None
        self.sigma  = None
        self.eq_std = None       # σ / sqrt(2θ)  — equilibrium std
        self.half_life = None    # ln(2) / θ      — bars to half-reversion

    def fit(self, log_prices: np.ndarray) -> bool:
        if len(log_prices) < 20:
            return False

        x_lag = log_prices[:-1]
        dx    = np.diff(log_prices)

        slope, intercept, _, p_value, _ = stats.linregress(x_lag, dx)

        theta = -slope
        if theta <= 1e-6:
            return False

        mu      = intercept / theta
        resids  = dx - (intercept + slope * x_lag)
        sigma   = np.std(resids, ddof=1)
        eq_std  = sigma / np.sqrt(2 * theta)

        if eq_std <= 0:
            return False

        self.mu        = mu
        self.theta     = theta
        self.sigma     = sigma
        self.eq_std    = eq_std
        self.half_life = np.log(2) / theta
        return True

    def z_score(self, log_price: float) -> Optional[float]:
        """OU-normalised z-score: (log_price - μ) / σ_eq"""
        if self.mu is None:
            return None
        return (log_price - self.mu) / self.eq_std

    def is_valid(self, max_half_life: float) -> bool:
        if self.half_life is None:
            return False
        return 1.0 < self.half_life < max_half_life


# =============================================================================
# PART 2: KALMAN FILTER  (strictly sequential — no lookahead)
# =============================================================================

class KalmanFilter:
    """
    1-D Kalman Filter for adaptive mean tracking.

    State model:    x_k  = x_{k-1}          (random walk in mean)
    Measurement:    y_k  = x_k + ε_k

    Q  — process noise variance  (how fast the true mean can drift)
    R  — measurement noise variance (how noisy the observations are)
    """

    def __init__(self, Q: float = 0.001, R: float = 1.0,
                 warmup: int = 30):
        self.Q      = Q
        self.R      = R
        self.warmup = warmup

        self._x = None
        self._P = None
        self._n = 0
        self._K_last = np.nan

    def reset(self, init_value: float):
        self._x = init_value
        self._P = 1.0
        self._n = 0

    def step(self, measurement: float) -> Optional[float]:
        if self._x is None:
            self.reset(measurement)

        P_pred = self._P + self.Q

        K       = P_pred / (P_pred + self.R)
        self._x = self._x + K * (measurement - self._x)
        self._P = (1 - K) * P_pred
        self._K_last = K
        self._n += 1

        return self._x if self._n > self.warmup else None

    @property
    def mean(self) -> Optional[float]:
        return self._x if (self._x is not None and self._n > self.warmup) else None

    @property
    def uncertainty(self) -> Optional[float]:
        return self._P if self._n > self.warmup else None


# =============================================================================
# PART 3: BOLLINGER BANDS + Z-SCORE  (vectorised, no state)
# =============================================================================

class BollingerBands:
    """Vectorised Bollinger Bands and rolling Z-Score."""

    def __init__(self, period: int = 14, std_mult: float = 2.0):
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
# PART 4: INTEGRATED FRAMEWORK  (sequential bar-by-bar)
# =============================================================================

class MeanReversionFramework:
    """
    Integrates all four methods into a single bar-by-bar signal generator.

    Signal scoring (weighted):
        OU z-score    weight 0.40
        BB z-score    weight 0.25
        Kalman dev    weight 0.25
        Half-life OK  weight 0.10  (binary gate — 0 or 1)

    Entry when composite score < -entry_threshold  (long)
                              or > +entry_threshold  (short)
    Exit  when |composite score| < exit_threshold
           or  |OU z-score|      > stop_zscore        (stop-loss)
           or  bars_held         > max_hold_days       (time exit)
    """

    def __init__(self,
                 ou_lookback     : int   = 40,
                 max_half_life   : float = 15.0,
                 kalman_Q        : float = 0.001,
                 kalman_R        : float = 1.0,
                 kalman_warmup   : int   = 30,
                 bb_period       : int   = 14,
                 bb_std          : float = 2.0,
                 trend_period    : int   = 50,
                 entry_threshold : float = 1.0,
                 exit_threshold  : float = 0.3,
                 stop_zscore     : float = 3.0,
                 max_hold_days   : int   = 10):

        self.ou_lookback     = ou_lookback
        self.max_half_life   = max_half_life
        self.entry_threshold = entry_threshold
        self.exit_threshold  = exit_threshold
        self.stop_zscore     = stop_zscore
        self.max_hold_days   = max_hold_days
        self.trend_period    = trend_period

        self._bb   = BollingerBands(bb_period, bb_std)
        self._kf   = KalmanFilter(kalman_Q, kalman_R, kalman_warmup)
        self._ou   = OrnsteinUhlenbeck()

    def run(self, prices: pd.Series) -> pd.DataFrame:
        bb_df   = self._bb.compute(prices)
        trend   = prices.rolling(self.trend_period).mean()
        log_px  = np.log(prices)

        n = len(prices)

        ou_mu      = np.full(n, np.nan)
        ou_hl      = np.full(n, np.nan)
        ou_z       = np.full(n, np.nan)
        kf_mean    = np.full(n, np.nan)
        kf_z       = np.full(n, np.nan)
        composite  = np.full(n, np.nan)
        signal     = np.zeros(n, dtype=int)

        position   = 0
        bars_held  = 0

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
                    ou_mu[i]  = self._ou.mu
                    ou_hl[i]  = self._ou.half_life
                    ou_z[i]   = self._ou.z_score(lp)

            w_ou, w_bb, w_kf = 0.40, 0.25, 0.25
            ou_ok = not np.isnan(ou_z[i])
            bb_ok = not np.isnan(bb_df['bb_zscore'].iloc[i])
            kf_ok = not np.isnan(kf_z[i])
            hl_ok = ou_ok and self._ou.is_valid(self.max_half_life)

            if ou_ok and bb_ok and kf_ok:
                gate  = 0.10 if hl_ok else -999
                score = (w_ou * ou_z[i]
                       + w_bb * bb_df['bb_zscore'].iloc[i]
                       + w_kf * kf_z[i]
                       + gate)
                composite[i] = score
            else:
                continue

            tr = trend.iloc[i]
            trend_up   = px > tr if not np.isnan(tr) else True
            trend_down = px < tr if not np.isnan(tr) else True

            if position != 0:
                bars_held += 1
                abs_ou = abs(ou_z[i]) if ou_ok else 0.0
                mean_revert = abs(score) < self.exit_threshold
                stop_hit    = abs_ou > self.stop_zscore
                time_exit   = bars_held >= self.max_hold_days

                if mean_revert or stop_hit or time_exit:
                    signal[i] = 0
                    position  = 0
                    bars_held = 0
                    continue

                signal[i] = position
                continue

            if position == 0:
                if score < -self.entry_threshold and trend_up:
                    signal[i] = 1
                    position  = 1
                    bars_held = 0
                elif score > self.entry_threshold and trend_down:
                    signal[i] = -1
                    position  = -1
                    bars_held = 0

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
            'signal'    : signal,
        }, index=prices.index)

        return df


# =============================================================================
# PART 5: BACKTEST ENGINE
# =============================================================================

class BacktestEngine:
    """
    Event-driven backtest with:
        - Fractional position sizing (risk_pct % of current equity)
        - Commission on notional traded
        - Correct peak-to-trough max drawdown
        - Annualised Sharpe on daily log-returns
        - Walk-forward split support
        - Profit factor in metrics
    """

    def __init__(self,
                 initial_cash : float = 10_000,
                 risk_pct     : float = 0.15,
                 commission   : float = 0.001):
        self.initial_cash = initial_cash
        self.risk_pct     = risk_pct
        self.commission   = commission

    def run(self, df: pd.DataFrame) -> Tuple[Dict, pd.DataFrame]:
        cash      = self.initial_cash
        position  = 0.0
        entry_px  = 0.0
        trades    = []
        equity_ts = []

        for i in range(len(df)):
            px  = df['price'].iloc[i]
            sig = df['signal'].iloc[i]

            mtm = cash + position * px
            equity_ts.append(mtm)

            if position != 0 and sig == 0:
                proceeds   = position * px * (1 - self.commission)
                pnl_pct    = (px / entry_px - 1) * np.sign(position)
                cash      += proceeds if position > 0 else abs(proceeds)
                trades.append({
                    'exit_price' : px,
                    'pnl_pct'   : pnl_pct,
                    'win'       : pnl_pct > 0,
                })
                position = 0.0

            if position == 0 and sig in (1, -1):
                size      = (mtm * self.risk_pct) / px
                cost      = size * px * (1 + self.commission)
                if cost <= cash:
                    if sig == 1:
                        cash     -= cost
                        position  = size
                    else:
                        cash     += size * px * (1 - self.commission)
                        position  = -size
                    entry_px = px

        equity_s = pd.Series(equity_ts, index=df.index, name='equity')
        metrics  = self._metrics(equity_s, trades)
        return metrics, equity_s

    @staticmethod
    def _metrics(equity: pd.Series, trades: list) -> Dict:
        log_ret  = np.log(equity / equity.shift(1)).dropna()
        ann      = 252

        roll_max = equity.cummax()
        drawdown = (equity - roll_max) / roll_max
        max_dd   = drawdown.min() * 100

        closed = [t for t in trades if 'pnl_pct' in t]
        wins   = [t for t in closed if t['win']]

        # ── Profit Factor ──────────────────────────────────────────────────
        gross_wins   = sum(t['pnl_pct'] for t in closed if t['win'])
        gross_losses = abs(sum(t['pnl_pct'] for t in closed if not t['win']))
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else np.inf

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
            'profit_factor'      : profit_factor,
        }


# =============================================================================
# PART 6: WALK-FORWARD VALIDATION
# =============================================================================

def walk_forward(prices       : pd.Series,
                 framework_kw : dict,
                 engine_kw    : dict,
                 n_splits      : int  = 5,
                 train_frac    : float = 0.70) -> pd.DataFrame:
    n     = len(prices)
    fold  = n // n_splits
    rows  = []

    for k in range(n_splits):
        start  = k * fold
        end    = start + fold if k < n_splits - 1 else n
        chunk  = prices.iloc[start:end]
        split  = int(len(chunk) * train_frac)

        fw   = MeanReversionFramework(**framework_kw)
        df   = fw.run(chunk)

        oos_df = df.iloc[split:].copy()
        if len(oos_df) < 10:
            continue

        eng = BacktestEngine(**engine_kw)
        m, _  = eng.run(oos_df)
        m['fold'] = k + 1
        m['oos_start'] = chunk.index[split]
        m['oos_end']   = chunk.index[-1]
        rows.append(m)

    return pd.DataFrame(rows).set_index('fold')


# =============================================================================
# PART 7: PLOTTING
# =============================================================================

def plot_results(df: pd.DataFrame, equity: pd.Series,
                 metrics: Dict, ticker: str):

    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor('#0d1117')
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    spine_c  = '#30363d'

    def style(ax):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e', labelsize=8)
        ax.xaxis.label.set_color('#8b949e')
        ax.yaxis.label.set_color('#8b949e')
        ax.title.set_color('#e6edf3')
        for sp in ax.spines.values():
            sp.set_edgecolor(spine_c)
        ax.grid(color=spine_c, linewidth=0.5, alpha=0.6)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df.index, df['price'],     color='#58a6ff', lw=1.2, label='Price')
    ax1.plot(df.index, df['bb_mid'],    color='#f0c040', lw=0.8, alpha=0.7, label='BB Mid')
    ax1.fill_between(df.index, df['bb_lower'], df['bb_upper'],
                     color='#58a6ff', alpha=0.08, label='BB Channel')
    buys  = df[df['signal'] == 1]
    sells = df[df['signal'] == -1]
    ax1.scatter(buys.index,  buys['price'],  color='#3fb950', marker='^', s=60, zorder=5, label='Long')
    ax1.scatter(sells.index, sells['price'], color='#f85149', marker='v', s=60, zorder=5, label='Short')
    ax1.set_title(f'{ticker} — Price & Bollinger Bands  (entry=1.0, bb=14, ou_lb=40)')
    ax1.legend(fontsize=7, facecolor='#161b22', edgecolor=spine_c,
               labelcolor='#e6edf3', ncol=6)
    style(ax1)

    ax2 = fig.add_subplot(gs[1, 0])
    comp = df['composite'].dropna()
    ax2.plot(comp.index, comp.values, color='#a371f7', lw=1)
    ax2.axhline(0,    color='#8b949e', lw=0.8, ls='--')
    ax2.axhline(1.0,  color='#f85149', lw=0.8, ls=':', label='+1.0 entry')
    ax2.axhline(-1.0, color='#3fb950', lw=0.8, ls=':', label='-1.0 entry')
    ax2.axhline(3.0,  color='#f85149', lw=0.6, ls='--', alpha=0.5, label='Stop ±3')
    ax2.axhline(-3.0, color='#f85149', lw=0.6, ls='--', alpha=0.5)
    ax2.set_title('Composite Z-Score')
    ax2.legend(fontsize=7, facecolor='#161b22', edgecolor=spine_c, labelcolor='#e6edf3')
    style(ax2)

    ax3 = fig.add_subplot(gs[1, 1])
    hl = df['ou_hl'].dropna()
    ax3.plot(hl.index, hl.values, color='#f0c040', lw=1)
    ax3.axhline(15, color='#f85149', lw=0.8, ls='--', label='Max HL=15')
    ax3.set_title('OU Half-Life (bars)')
    ax3.set_ylabel('bars', color='#8b949e')
    ax3.legend(fontsize=7, facecolor='#161b22', edgecolor=spine_c, labelcolor='#e6edf3')
    style(ax3)

    ax4 = fig.add_subplot(gs[2, 0])
    ret = (equity / equity.iloc[0] - 1) * 100
    ax4.plot(ret.index, ret.values, color='#3fb950', lw=1.5)
    ax4.fill_between(ret.index, ret.values, 0,
                     where=(ret.values >= 0), color='#3fb950', alpha=0.15)
    ax4.fill_between(ret.index, ret.values, 0,
                     where=(ret.values <  0), color='#f85149', alpha=0.15)
    ax4.axhline(0, color='#8b949e', lw=0.8)
    ax4.set_title('Equity Curve — Cumulative Return (%)')
    style(ax4)

    ax5 = fig.add_subplot(gs[2, 1])
    dd  = (equity / equity.cummax() - 1) * 100
    ax5.fill_between(dd.index, dd.values, 0, color='#f85149', alpha=0.4)
    ax5.plot(dd.index, dd.values, color='#f85149', lw=0.8)
    ax5.set_title('Drawdown (%)')
    style(ax5)

    s = metrics
    ann = (f"Return: {s['total_return_pct']:+.1f}%  |  "
           f"Ann: {s['annualised_return']:+.1f}%  |  "
           f"Sharpe: {s['sharpe_ratio']:.2f}  |  "
           f"MaxDD: {s['max_drawdown_pct']:.1f}%  |  "
           f"WR: {s['win_rate_pct']:.1f}%  |  "
           f"PF: {s['profit_factor']:.2f}  |  "
           f"Trades: {s['total_trades']}")
    fig.text(0.5, 0.01, ann, ha='center', va='bottom',
             color='#8b949e', fontsize=9,
             bbox=dict(facecolor='#161b22', edgecolor=spine_c, boxstyle='round,pad=0.4'))

    plt.suptitle(f'Integrated Mean Reversion Framework — v2.1  |  {ticker}',
                 color='#e6edf3', fontsize=13, y=1.01)

    out = rf'C:\Users\Jash\Downloads\mean_reversion_dashboard_{ticker.replace("/", "-").replace("=", "")}.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    print(f"OK Dashboard saved -> {out}")


# =============================================================================
# PART 8: MAIN RUNNER
# =============================================================================

FRAMEWORK_DEFAULTS = dict(
    ou_lookback     = 40,
    max_half_life   = 15.0,
    kalman_Q        = 0.001,
    kalman_R        = 1.0,
    kalman_warmup   = 30,
    bb_period       = 14,
    bb_std          = 2.0,
    trend_period    = 50,
    entry_threshold = 1.0,
    exit_threshold  = 0.3,
    stop_zscore     = 3.0,
    max_hold_days   = 10,
)

ENGINE_DEFAULTS = dict(
    initial_cash = 10_000,
    risk_pct     = 0.15,
    commission   = 0.001,
)


def run(ticker     : str   = 'ETH-USD',
        start_date : str   = '2020-01-01',
        end_date   : str   = '2024-12-31',
        wf_splits  : int   = 5,
        **overrides):

    sep = "=" * 70
    print(sep)
    print("  INTEGRATED MEAN REVERSION FRAMEWORK  v2.1")
    print(sep)
    print(f"  Ticker   : {ticker}")
    print(f"  Period   : {start_date} -> {end_date}")
    print(f"  Capital  : ${ENGINE_DEFAULTS['initial_cash']:,.0f}")
    print(sep)

    print("\n[1/4] Downloading data …")
    raw = yf.download(ticker, start=start_date, end=end_date,
                      auto_adjust=True, progress=False)
    if raw.empty:
        print(f"ERROR: no data for {ticker}")
        return None
    prices = raw['Close'].squeeze().dropna()
    print(f"      {len(prices)} bars  ({prices.index[0].date()} -> {prices.index[-1].date()})")

    print("\n[2/4] Running full-sample analysis …")
    fw_kw = {**FRAMEWORK_DEFAULTS, **overrides}
    fw    = MeanReversionFramework(**fw_kw)
    df    = fw.run(prices)

    eng     = BacktestEngine(**ENGINE_DEFAULTS)
    metrics, equity = eng.run(df)
    print("      Done.")

    print(f"\n[3/4] Walk-forward validation ({wf_splits} folds) …")
    wf_results = walk_forward(prices, fw_kw, ENGINE_DEFAULTS, n_splits=wf_splits)
    print("      Done.")

    print(f"\n{sep}")
    print("  FULL-SAMPLE PERFORMANCE")
    print(sep)
    for k, v in metrics.items():
        label = k.replace('_', ' ').title()
        val   = f"${v:,.2f}" if 'cash' in k or 'value' in k else \
                f"{v:.2f}%" if 'pct' in k or 'return' in k or 'vol' in k else \
                f"{v:.2f}"
        print(f"  {label:<25} {val}")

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

    print("\n[4/4] Generating dashboard …")
    plot_results(df, equity, metrics, ticker)

    return {'df': df, 'metrics': metrics, 'equity': equity,
            'walk_forward': wf_results}


# =============================================================================
if __name__ == "__main__":

    # ── Single tuned run on ETH-USD ─────────────────────────────────────────
    results = run(
        ticker     = 'ETH-USD',
        start_date = '2020-01-01',
        end_date   = '2024-12-31',
    )

    # ── Multi-asset sweep ───────────────────────────────────────────────────
    # Uncomment to run all assets back-to-back:
    #
    # tickers = ['ETH-USD', 'BTC-USD', 'SOL-USD', 'AAPL', 'MSFT', 'GC=F', 'EURUSD=X']
    # for t in tickers:
    #     print(f"\n{'='*40}\n  {t}\n{'='*40}")
    #     run(ticker=t, start_date='2020-01-01', end_date='2024-12-31')
