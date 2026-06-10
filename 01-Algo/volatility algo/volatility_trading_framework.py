"""
=============================================================================
TRIPLE-MODEL VOLATILITY TRADING FRAMEWORK
Combining: GARCH(1,1) + VIX Mean Reversion + Bollinger Bands on Volatility
=============================================================================
Author:   Quantitative Research Team
Version:  2.0 (Production)
Date:     June 2026

Description:
    A complete volatility mean-reversion trading framework that generates
    directional signals on VIX futures using three complementary models:
      1. GARCH(1,1)  — conditional volatility forecasting via MLE
      2. VIX Z-Score — mean-reversion signal on implied volatility
      3. Bollinger Bands on VIX — bandwidth extreme detection

    Signals are combined by majority vote (2/3).  The backtest includes:
      - Realistic slippage (bid-ask half-spread on VIX futures)
      - Commission per contract
      - Time-based exit (max holding period)
      - Signal-reversal exit
      - Drawdown tracking

Requirements:
    pip install arch statsmodels numpy pandas scipy matplotlib yfinance

Usage:
    python volatility_trading_framework.py

    Or import and call programmatically:
        from volatility_trading_framework import run_framework
        results = run_framework()
=============================================================================
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Try to import optional heavy dependencies gracefully
# ---------------------------------------------------------------------------
try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    warnings.warn(
        "arch library not found – falling back to OLS GARCH approximation. "
        "Install with: pip install arch",
        stacklevel=2,
    )

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    warnings.warn(
        "yfinance not found – will use synthetic data for demonstration. "
        "Install with: pip install yfinance",
        stacklevel=2,
    )


# =============================================================================
# SECTION 1 — GARCH(1,1) VOLATILITY FORECASTER
# =============================================================================

class GARCHVolatilityForecaster:
    """
    GARCH(1,1) conditional volatility model.

    Model specification
    -------------------
        r_t   = μ + ε_t,          ε_t ~ N(0, σ²_t)
        σ²_t  = ω + α·ε²_{t-1} + β·σ²_{t-1}

    Constraints (stationarity / mean-reversion)
    --------------------------------------------
        ω > 0,  α ≥ 0,  β ≥ 0,  α + β < 1

    Long-run variance
    -----------------
        σ²_∞ = ω / (1 − α − β)

    Parameters
    ----------
    p : int
        ARCH order (number of lagged squared residuals).
    q : int
        GARCH order (number of lagged conditional variances).
    """

    def __init__(self, p: int = 1, q: int = 1) -> None:
        self.p = p
        self.q = q
        self.omega: Optional[float] = None
        self.alpha: Optional[float] = None
        self.beta: Optional[float] = None
        self.long_run_var: Optional[float] = None
        self.fitted: bool = False

    # ------------------------------------------------------------------
    def fit(self, returns: np.ndarray) -> Dict[str, float]:
        """
        Estimate GARCH parameters via Maximum Likelihood Estimation (MLE)
        using the `arch` library, with an OLS-based fallback.

        Parameters
        ----------
        returns : np.ndarray
            Array of log returns (not percentages).

        Returns
        -------
        dict with keys: omega, alpha, beta, long_run_var,
                        long_run_vol_ann, persistence, half_life_days
        """
        if len(returns) < 60:
            raise ValueError("Need at least 60 observations to fit GARCH.")

        returns_pct = returns * 100  # arch expects percentage returns

        if ARCH_AVAILABLE:
            params = self._fit_mle(returns_pct)
        else:
            params = self._fit_ols_approx(returns)

        self.omega = params["omega"]
        self.alpha = params["alpha"]
        self.beta  = params["beta"]
        persistence = self.alpha + self.beta

        # Guard: if persistence ≥ 1 the model is non-stationary; clamp.
        if persistence >= 1.0:
            scale = 0.98 / persistence
            self.alpha *= scale
            self.beta  *= scale
            persistence = self.alpha + self.beta

        self.long_run_var = self.omega / (1.0 - persistence)

        self.fitted = True

        half_life = (
            np.log(0.5) / np.log(persistence)
            if persistence > 0 else np.inf
        )

        return {
            "omega":          self.omega,
            "alpha":          self.alpha,
            "beta":           self.beta,
            "long_run_var":   self.long_run_var,
            # annualised long-run vol (returns were in %, scale back)
            "long_run_vol_ann": np.sqrt(self.long_run_var / 1e4 * 252) * 100,
            "persistence":    persistence,
            "half_life_days": half_life,
        }

    def _fit_mle(self, returns_pct: np.ndarray) -> Dict[str, float]:
        """Fit via arch library MLE."""
        am = arch_model(
            returns_pct,
            mean="Constant",
            vol="Garch",
            p=self.p,
            q=self.q,
            dist="normal",
        )
        res = am.fit(disp="off", show_warning=False)
        return {
            "omega": float(res.params["omega"]),
            "alpha": float(res.params["alpha[1]"]),
            "beta":  float(res.params["beta[1]"]),
        }

    def _fit_ols_approx(self, returns: np.ndarray) -> Dict[str, float]:
        """
        OLS approximation when arch is unavailable.
        Regress squared returns on lagged squared returns (ARCH approximation)
        and assume typical financial persistence for beta.
        """
        sq = returns ** 2
        y  = sq[1:]
        X  = sq[:-1]
        # Simple OLS: E[r²_t] = ω + α·r²_{t-1}
        alpha_ols, omega, *_ = np.polyfit(X, y, 1)
        alpha_ols = max(0.0, min(alpha_ols, 0.3))
        omega     = max(1e-8, omega)
        beta      = max(0.0, min(0.88 - alpha_ols, 0.94))
        return {"omega": omega, "alpha": alpha_ols, "beta": beta}

    # ------------------------------------------------------------------
    def forecast(
        self, returns: np.ndarray, horizon: int = 1
    ) -> Tuple[float, float]:
        """
        Multi-step ahead variance forecast using the GARCH recursion:

            σ²_{t+h} = σ²_∞ + (α+β)^h · (σ²_t − σ²_∞)

        Parameters
        ----------
        returns : np.ndarray
            Recent log returns used to seed the current conditional variance.
        horizon : int
            Forecast horizon in days.

        Returns
        -------
        (forecast_vol_ann, forecast_variance)
            forecast_vol_ann : annualised forecast volatility (%)
            forecast_variance : raw conditional variance
        """
        if not self.fitted:
            raise RuntimeError("Call .fit() before .forecast().")

        # Seed σ²_t with the 20-day rolling variance of the raw series
        sigma2_t = float(np.var(returns[-20:]))

        # h-step-ahead GARCH forecast
        persistence = self.alpha + self.beta
        lrv = self.long_run_var / 1e4  # convert from pct² to decimal²

        forecast_var = lrv + (persistence ** horizon) * (sigma2_t - lrv)
        forecast_var = max(forecast_var, 1e-10)

        forecast_vol_ann = np.sqrt(forecast_var * 252) * 100
        return forecast_vol_ann, forecast_var

    # ------------------------------------------------------------------
    def signal(
        self,
        returns: np.ndarray,
        current_vol_ann: float,
        threshold_pct: float = 5.0,
    ) -> int:
        """
        Generate directional signal based on GARCH forecast vs. current vol.

        Returns
        -------
        +1 (LONG VIX)  : forecast > current + threshold
        -1 (SHORT VIX) : forecast < current − threshold
         0 (NEUTRAL)   : within threshold band
        """
        forecast_vol, _ = self.forecast(returns, horizon=1)
        diff = forecast_vol - current_vol_ann
        if diff > threshold_pct:
            return 1
        elif diff < -threshold_pct:
            return -1
        return 0


# =============================================================================
# SECTION 2 — VIX MEAN-REVERSION CALCULATOR
# =============================================================================

class VIXMeanReversionCalculator:
    """
    Detects when VIX has deviated significantly from its long-run mean,
    generating a mean-reversion signal.

    Key VIX properties (empirical, 2004-2024):
      - Long-run mean  ≈ 19.5
      - Mean half-life ≈ 1.5 trading days
      - Volatility risk premium: implied vol > realised vol on average

    Signal logic
    ------------
    Uses a rolling Z-score.  Hard-coded thresholds provide additional
    anchoring at empirically significant VIX levels.
    """

    VIX_LONG_RUN_MEAN: float = 19.5   # 2004-2024 empirical average
    VIX_SPIKE_THRESHOLD: float = 28.0  # historically 80th percentile
    VIX_CALM_THRESHOLD: float = 13.0   # historically 20th percentile

    def __init__(
        self,
        lookback: int = 63,        # ~3 months of trading days
        zscore_long: float = -1.0,
        zscore_short: float = 1.0,
    ) -> None:
        self.lookback      = lookback
        self.zscore_long   = zscore_long   # z-score to trigger LONG VIX
        self.zscore_short  = zscore_short  # z-score to trigger SHORT VIX

    # ------------------------------------------------------------------
    def compute_zscore(self, vix_series: pd.Series) -> pd.Series:
        """Rolling z-score of VIX using a trailing window."""
        mu    = vix_series.rolling(self.lookback).mean()
        sigma = vix_series.rolling(self.lookback).std()
        return (vix_series - mu) / sigma.replace(0, np.nan)

    # ------------------------------------------------------------------
    def generate_signals(self, vix_series: pd.Series) -> pd.Series:
        """
        Vectorised signal generation over a full VIX series.

        Returns
        -------
        pd.Series of int (+1 / -1 / 0)
        """
        z = self.compute_zscore(vix_series)
        sig = pd.Series(0, index=vix_series.index, dtype=int)

        # Z-score thresholds
        sig[z <= self.zscore_long]  =  1   # VIX unusually low → LONG
        sig[z >= self.zscore_short] = -1   # VIX unusually high → SHORT

        # Hard-coded regime thresholds (override z-score near extremes)
        sig[vix_series >= self.VIX_SPIKE_THRESHOLD] = -1
        sig[vix_series <= self.VIX_CALM_THRESHOLD]  =  1

        return sig


# =============================================================================
# SECTION 3 — BOLLINGER BANDS ON VIX
# =============================================================================

class BollingerBandSignal:
    """
    Applies Bollinger Bands directly to VIX to detect volatility extremes.

    Bandwidth = (Upper − Lower) / Middle = 4σ / MA

    A wide bandwidth indicates VIX is at an extreme and likely to revert.
    A narrow bandwidth suggests a breakout (volatility spike) is imminent.

    Signal logic
    ------------
    %B position:
      %B > 1  → VIX above upper band → SHORT VIX (overbought)
      %B < 0  → VIX below lower band → LONG VIX  (oversold)
    Bandwidth:
      bandwidth > high_bw → VIX range extreme → SHORT VIX
      bandwidth < low_bw  → VIX compressed    → LONG VIX
    """

    def __init__(
        self,
        period: int    = 20,
        num_std: float = 2.0,
        high_bw: float = 0.40,   # bandwidth > 40% → extreme high vol
        low_bw: float  = 0.15,   # bandwidth < 15% → extreme low vol
    ) -> None:
        self.period  = period
        self.num_std = num_std
        self.high_bw = high_bw
        self.low_bw  = low_bw

    # ------------------------------------------------------------------
    def compute_bands(self, vix: pd.Series) -> pd.DataFrame:
        """
        Compute Bollinger Bands on the VIX series.

        Returns
        -------
        DataFrame with columns: mid, upper, lower, bandwidth, pct_b
        """
        mid    = vix.rolling(self.period).mean()
        sigma  = vix.rolling(self.period).std()
        upper  = mid + self.num_std * sigma
        lower  = mid - self.num_std * sigma

        bandwidth = (upper - lower) / mid.replace(0, np.nan)
        pct_b     = (vix - lower) / (upper - lower).replace(0, np.nan)

        return pd.DataFrame({
            "mid":       mid,
            "upper":     upper,
            "lower":     lower,
            "bandwidth": bandwidth,
            "pct_b":     pct_b,
        })

    # ------------------------------------------------------------------
    def generate_signals(self, vix: pd.Series) -> pd.Series:
        """
        Vectorised signal generation.

        Returns
        -------
        pd.Series of int (+1 / -1 / 0)
        """
        bands = self.compute_bands(vix)
        sig   = pd.Series(0, index=vix.index, dtype=int)

        # %B extremes
        sig[bands["pct_b"] > 1.0] = -1   # above upper band → SHORT
        sig[bands["pct_b"] < 0.0] =  1   # below lower band → LONG

        # Bandwidth extremes (override if bandwidth confirms)
        sig[bands["bandwidth"] > self.high_bw] = -1
        sig[bands["bandwidth"] < self.low_bw]  =  1

        return sig


# =============================================================================
# SECTION 4 — INTEGRATED FRAMEWORK
# =============================================================================

class TripleModelVolatilityFramework:
    """
    Combines GARCH, VIX Mean-Reversion, and Bollinger-Band signals into a
    single majority-vote signal for directional VIX-futures trading.

    Signal aggregation
    ------------------
    At each bar the three models independently vote +1, -1, or 0.
    A position is opened when at least `vote_threshold` models agree.
    Default threshold = 2 (majority of 3).

    Parameters
    ----------
    garch_threshold_pct : float
        Minimum % difference between GARCH forecast and current realised vol
        needed to cast a GARCH vote.
    vote_threshold : int
        Minimum number of agreeing signals required to open a position (1–3).
    garch_lookback : int
        Number of days of returns used to fit the GARCH model and seed
        the current-vol estimate.
    """

    def __init__(
        self,
        garch_threshold_pct: float = 5.0,
        vote_threshold: int        = 2,
        garch_lookback: int        = 252,
        vix_lookback: int          = 63,
        bb_period: int             = 20,
        bb_num_std: float          = 2.0,
        bb_high_bw: float          = 0.40,
        bb_low_bw: float           = 0.15,
    ) -> None:
        self.garch_threshold_pct = garch_threshold_pct
        self.vote_threshold      = vote_threshold
        self.garch_lookback      = garch_lookback

        self.garch  = GARCHVolatilityForecaster(p=1, q=1)
        self.vix_mr = VIXMeanReversionCalculator(lookback=vix_lookback)
        self.bbands = BollingerBandSignal(
            period=bb_period,
            num_std=bb_num_std,
            high_bw=bb_high_bw,
            low_bw=bb_low_bw,
        )

    # ------------------------------------------------------------------
    def run(
        self,
        spx_prices: pd.Series,
        vix: pd.Series,
    ) -> pd.DataFrame:
        """
        Build indicator DataFrame with per-bar signals.

        Parameters
        ----------
        spx_prices : pd.Series
            S&P 500 (or any underlying) daily close prices.
            Used to compute log returns for GARCH.
        vix : pd.Series
            VIX index daily close values.

        Returns
        -------
        pd.DataFrame with columns:
            spx, vix, log_ret, realised_vol_ann,
            garch_signal, vix_signal, bb_signal,
            combined_signal, signal_strength
        """
        df = pd.DataFrame({"spx": spx_prices, "vix": vix}).dropna()
        df["log_ret"] = np.log(df["spx"] / df["spx"].shift(1))

        # Realised volatility: 20-day rolling, annualised
        df["realised_vol_ann"] = (
            df["log_ret"].rolling(20).std() * np.sqrt(252) * 100
        )

        # ── GARCH signals (rolling fit, re-estimated every 21 days) ──
        garch_signals = self._rolling_garch_signals(df)
        df["garch_signal"] = garch_signals

        # ── VIX mean-reversion signals ──
        df["vix_signal"] = self.vix_mr.generate_signals(df["vix"])

        # ── Bollinger-Band signals on VIX ──
        df["bb_signal"] = self.bbands.generate_signals(df["vix"])

        # ── Combined majority-vote signal ──
        df["combined_signal"], df["signal_strength"] = zip(
            *df.apply(self._vote, axis=1)
        )

        return df

    # ------------------------------------------------------------------
    def _rolling_garch_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Fit GARCH on a rolling window (every 21 days) and generate signals.
        Uses the most recently fitted parameters between re-fit dates.
        """
        signals = pd.Series(0, index=df.index, dtype=int)
        last_fit_idx = -9999
        fitted = False

        for i in range(self.garch_lookback, len(df)):
            # Re-fit every 21 trading days (≈ monthly)
            if (i - last_fit_idx) >= 21:
                rets = df["log_ret"].iloc[i - self.garch_lookback : i].dropna().values
                try:
                    self.garch.fit(rets)
                    fitted = True
                    last_fit_idx = i
                except Exception:
                    pass

            if not fitted:
                continue

            rets = df["log_ret"].iloc[max(0, i - 60) : i].dropna().values
            current_vol = df["realised_vol_ann"].iloc[i]

            if np.isnan(current_vol):
                continue

            try:
                sig = self.garch.signal(
                    rets, current_vol, self.garch_threshold_pct
                )
                signals.iloc[i] = sig
            except Exception:
                pass

        return signals

    # ------------------------------------------------------------------
    @staticmethod
    def _vote(row: pd.Series) -> Tuple[int, int]:
        """Majority-vote aggregation of the three model signals."""
        votes  = [row["garch_signal"], row["vix_signal"], row["bb_signal"]]
        long_  = sum(v == 1  for v in votes)
        short_ = sum(v == -1 for v in votes)

        if long_ >= 2:
            return 1, long_
        elif short_ >= 2:
            return -1, short_
        return 0, max(long_, short_)


# =============================================================================
# SECTION 5 — BACKTESTING ENGINE
# =============================================================================

class VIXFuturesBacktest:
    """
    Event-driven backtest for VIX futures directional trading.

    Realistic cost model
    --------------------
    VIX futures contract multiplier : $1,000 per VIX point
    Commission per contract (RT)     : $4.00  (industry average, 2023)
    Bid-ask half-spread              : 0.05 VIX points (typical liquid mkt)
    Slippage per contract            : spread × multiplier = $50

    Risk controls
    -------------
    - Maximum position = 1 contract (fixed sizing for clarity; extend
      with Kelly or fixed-fraction for live trading).
    - Time-based exit after `max_hold_days` trading days.
    - Signal-reversal exit when opposing signal ≥ vote_threshold.
    - No pyramiding.

    Parameters
    ----------
    initial_cash : float
        Starting portfolio value in USD.
    commission_per_rt : float
        Round-turn commission in USD per contract.
    slippage_per_contract : float
        One-way slippage in USD per contract.
    max_hold_days : int
        Force exit if position held longer than this many days.
    """

    MULTIPLIER: int = 1_000  # $ per VIX point

    def __init__(
        self,
        initial_cash: float         = 100_000,
        commission_per_rt: float    = 4.0,
        slippage_per_contract: float= 50.0,
        max_hold_days: int          = 10,
    ) -> None:
        self.initial_cash            = initial_cash
        self.commission_per_rt       = commission_per_rt
        self.slippage_per_contract   = slippage_per_contract
        self.max_hold_days           = max_hold_days

    # ------------------------------------------------------------------
    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict]]:
        """
        Execute backtest on the signal DataFrame produced by
        TripleModelVolatilityFramework.run().

        Returns
        -------
        equity_df : pd.DataFrame
            Daily portfolio equity and drawdown.
        trade_log : list of dict
            One record per completed trade.
        """
        cash        = self.initial_cash
        position    = 0           # +1 long, -1 short, 0 flat
        entry_price = 0.0         # VIX level at entry
        entry_day   = 0           # bar index at entry
        equity      = []
        trade_log: List[Dict] = []

        cost_one_way = (
            self.commission_per_rt / 2 + self.slippage_per_contract
        )

        for i, (idx, row) in enumerate(df.iterrows()):
            vix    = row["vix"]
            signal = row["combined_signal"]

            # Mark-to-market P&L on open position
            mtm_pnl = 0.0
            if position != 0:
                mtm_pnl = position * (vix - entry_price) * self.MULTIPLIER

            portfolio_value = cash + mtm_pnl
            equity.append({"date": idx, "equity": portfolio_value})

            # ── Entry logic ──────────────────────────────────────────
            if position == 0 and signal != 0:
                # Deduct entry costs from cash
                cash -= cost_one_way
                position    = signal
                entry_price = vix
                entry_day   = i

            # ── Exit logic ───────────────────────────────────────────
            elif position != 0:
                days_held      = i - entry_day
                signal_reversed = (signal == -position)
                time_exit      = (days_held >= self.max_hold_days)

                if signal_reversed or time_exit:
                    gross_pnl = position * (vix - entry_price) * self.MULTIPLIER
                    net_pnl   = gross_pnl - 2 * cost_one_way  # round-turn
                    cash      = cash + gross_pnl - cost_one_way  # exit cost

                    trade_log.append({
                        "entry_date":   df.index[entry_day],
                        "exit_date":    idx,
                        "direction":    "LONG" if position == 1 else "SHORT",
                        "entry_vix":    entry_price,
                        "exit_vix":     vix,
                        "days_held":    days_held,
                        "gross_pnl":    gross_pnl,
                        "net_pnl":      net_pnl,
                        "exit_reason":  "signal" if signal_reversed else "time",
                    })

                    position    = 0
                    entry_price = 0.0

        equity_df = pd.DataFrame(equity).set_index("date")
        equity_df["drawdown"] = (
            equity_df["equity"].cummax() - equity_df["equity"]
        )
        equity_df["drawdown_pct"] = (
            equity_df["drawdown"] / equity_df["equity"].cummax() * 100
        )
        return equity_df, trade_log


# =============================================================================
# SECTION 6 — PERFORMANCE ANALYTICS
# =============================================================================

def compute_performance_metrics(
    equity_df: pd.DataFrame,
    trade_log: List[Dict],
    initial_cash: float,
    risk_free_rate: float = 0.04,
) -> Dict[str, float]:
    """
    Compute standard quantitative performance metrics.

    Parameters
    ----------
    equity_df : pd.DataFrame
        Output of VIXFuturesBacktest.run().
    trade_log : list of dict
        Trade records from VIXFuturesBacktest.run().
    initial_cash : float
    risk_free_rate : float
        Annual risk-free rate (default 4% ≈ 2023 US T-bill level).

    Returns
    -------
    dict of named metrics
    """
    eq      = equity_df["equity"]
    daily_r = eq.pct_change().dropna()
    n_days  = len(daily_r)
    n_years = n_days / 252

    # ── Return metrics ───────────────────────────────────────────────
    total_return     = (eq.iloc[-1] / initial_cash - 1) * 100
    ann_return       = ((eq.iloc[-1] / initial_cash) ** (1 / max(n_years, 0.01)) - 1) * 100
    daily_rfr        = risk_free_rate / 252
    excess_daily     = daily_r - daily_rfr

    # ── Risk metrics ─────────────────────────────────────────────────
    ann_vol          = daily_r.std() * np.sqrt(252) * 100
    sharpe           = (excess_daily.mean() / daily_r.std()) * np.sqrt(252) if daily_r.std() > 0 else 0.0
    sortino_denom    = daily_r[daily_r < 0].std()
    sortino          = (excess_daily.mean() / sortino_denom) * np.sqrt(252) if sortino_denom > 0 else 0.0
    max_dd           = equity_df["drawdown_pct"].max()
    calmar           = ann_return / max_dd if max_dd > 0 else np.inf

    # ── Trade metrics ────────────────────────────────────────────────
    trades_df        = pd.DataFrame(trade_log) if trade_log else pd.DataFrame()
    n_trades         = len(trades_df)

    if n_trades > 0:
        winners      = trades_df[trades_df["net_pnl"] > 0]
        losers       = trades_df[trades_df["net_pnl"] <= 0]
        win_rate     = len(winners) / n_trades * 100
        avg_win      = winners["net_pnl"].mean() if len(winners) > 0 else 0.0
        avg_loss     = losers["net_pnl"].mean()  if len(losers)  > 0 else 0.0
        profit_factor= (
            winners["net_pnl"].sum() / abs(losers["net_pnl"].sum())
            if losers["net_pnl"].sum() != 0 else np.inf
        )
        avg_hold     = trades_df["days_held"].mean()
        total_net    = trades_df["net_pnl"].sum()
    else:
        win_rate = avg_win = avg_loss = profit_factor = avg_hold = total_net = 0.0

    return {
        "initial_cash_usd":     initial_cash,
        "final_equity_usd":     eq.iloc[-1],
        "total_return_pct":     total_return,
        "ann_return_pct":       ann_return,
        "ann_volatility_pct":   ann_vol,
        "sharpe_ratio":         sharpe,
        "sortino_ratio":        sortino,
        "max_drawdown_pct":     max_dd,
        "calmar_ratio":         calmar,
        "n_trades":             n_trades,
        "win_rate_pct":         win_rate,
        "avg_win_usd":          avg_win,
        "avg_loss_usd":         avg_loss,
        "profit_factor":        profit_factor,
        "avg_hold_days":        avg_hold,
        "total_net_pnl_usd":    total_net,
    }


# =============================================================================
# SECTION 7 — DATA LOADING  (real or synthetic)
# =============================================================================

def load_data(
    start: str = "2013-01-01",
    end:   str = "2019-12-31",
) -> Tuple[pd.Series, pd.Series]:
    """
    Download SPX and VIX from Yahoo Finance.
    Falls back to a fully-synthetic dataset if yfinance is unavailable
    or the download fails.

    Returns
    -------
    (spx_prices, vix_series) — aligned daily closes.
    """
    if YFINANCE_AVAILABLE:
        try:
            raw = yf.download(
                ["^GSPC", "^VIX"],
                start=start,
                end=end,
                progress=False,
                auto_adjust=True,
            )
            spx = raw["Close"]["^GSPC"].dropna()
            vix = raw["Close"]["^VIX"].dropna()
            common = spx.index.intersection(vix.index)
            if len(common) > 200:
                print(f"  Downloaded {len(common)} days from Yahoo Finance.")
                return spx.loc[common], vix.loc[common]
        except Exception as e:
            print(f"  Yahoo Finance download failed ({e}). Using synthetic data.")

    print("  Generating synthetic SPX/VIX data for demonstration.")
    return _synthetic_data(start, end)


def _synthetic_data(
    start: str, end: str
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate correlated synthetic SPX and VIX series that reproduce the
    key statistical properties of the real market:
      - Negative SPX/VIX correlation  (≈ −0.75)
      - VIX mean-reversion to ~19.5
      - Volatility clustering in both series
    """
    rng   = np.random.default_rng(seed=42)
    dates = pd.bdate_range(start=start, end=end)
    n     = len(dates)

    # Correlated shocks
    cov  = [[1.0, -0.75], [-0.75, 1.0]]
    shks = rng.multivariate_normal([0, 0], cov, size=n)

    # SPX: GBM with stochastic vol
    spx_sigma = 0.012
    spx_ret   = 0.0003 + spx_sigma * shks[:, 0]
    spx       = 2000.0 * np.exp(np.cumsum(spx_ret))

    # VIX: mean-reverting Ornstein-Uhlenbeck
    vix_mean  = 19.5
    kappa     = 0.10    # mean-reversion speed
    vix_sigma = 2.5
    vix       = np.zeros(n)
    vix[0]    = vix_mean
    for t in range(1, n):
        vix[t] = (
            vix[t-1]
            + kappa * (vix_mean - vix[t-1])
            + vix_sigma * shks[t, 1]
        )
        vix[t] = max(vix[t], 8.0)   # VIX floor

    return (
        pd.Series(spx, index=dates, name="^GSPC"),
        pd.Series(vix, index=dates, name="^VIX"),
    )


# =============================================================================
# SECTION 8 — VISUALISATION
# =============================================================================

def plot_results(
    df: pd.DataFrame,
    equity_df: pd.DataFrame,
    metrics: Dict[str, float],
    trade_log: List[Dict],
    save_path: str = "/mnt/user-data/outputs/volatility_framework_results.png",
) -> None:
    """
    Produce a 4-panel summary chart and save to disk.

    Panels
    ------
    1. VIX with Bollinger Bands and entry/exit signals
    2. Three model signals over time
    3. Equity curve with drawdown shading
    4. Trade P&L distribution
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 20))
    fig.suptitle(
        "Triple-Model Volatility Trading Framework\n"
        "GARCH(1,1)  +  VIX Mean Reversion  +  Bollinger Bands on VIX",
        fontsize=14, fontweight="bold", y=0.98,
    )

    dates = df.index

    # ── Panel 1: VIX with Bollinger Bands & signals ──────────────────
    ax1 = axes[0]
    bb  = BollingerBandSignal().compute_bands(df["vix"])

    ax1.plot(dates, df["vix"],     color="#1f77b4", lw=1.5, label="VIX")
    ax1.plot(dates, bb["mid"],     color="orange",  lw=1.0, ls="--", label="BB Mid (20d MA)")
    ax1.plot(dates, bb["upper"],   color="red",     lw=0.8, ls=":",  label="BB Upper")
    ax1.plot(dates, bb["lower"],   color="green",   lw=0.8, ls=":",  label="BB Lower")
    ax1.axhline(VIXMeanReversionCalculator.VIX_LONG_RUN_MEAN,
                color="purple", lw=0.7, ls="-.", alpha=0.6, label="LR Mean (19.5)")

    # Entry markers
    long_idx  = df[df["combined_signal"] ==  1].index
    short_idx = df[df["combined_signal"] == -1].index
    ax1.scatter(long_idx,  df.loc[long_idx,  "vix"], marker="^", color="green", s=40, zorder=5, label="LONG signal")
    ax1.scatter(short_idx, df.loc[short_idx, "vix"], marker="v", color="red",   s=40, zorder=5, label="SHORT signal")

    ax1.set_ylabel("VIX Level")
    ax1.set_title("VIX with Bollinger Bands and Combined Signals")
    ax1.legend(loc="upper right", fontsize=7, ncol=3)
    ax1.grid(alpha=0.3)

    # ── Panel 2: Individual model signals ────────────────────────────
    ax2 = axes[1]
    ax2.step(dates, df["garch_signal"], where="post", color="blue",   lw=1, label="GARCH signal",  alpha=0.7)
    ax2.step(dates, df["vix_signal"],   where="post", color="purple", lw=1, label="VIX MR signal", alpha=0.7)
    ax2.step(dates, df["bb_signal"],    where="post", color="orange", lw=1, label="BB signal",     alpha=0.7)
    ax2.axhline(0, color="black", lw=0.5)
    ax2.set_yticks([-1, 0, 1])
    ax2.set_yticklabels(["SHORT", "NEUTRAL", "LONG"])
    ax2.set_ylabel("Signal")
    ax2.set_title("Individual Model Signals")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    # ── Panel 3: Equity curve with drawdown ──────────────────────────
    ax3  = axes[2]
    ax3b = ax3.twinx()

    ax3.plot(equity_df.index, equity_df["equity"], color="#2ca02c", lw=2, label="Portfolio equity")
    ax3.axhline(metrics["initial_cash_usd"], color="black", lw=0.7, ls="--", alpha=0.5)
    ax3b.fill_between(
        equity_df.index, -equity_df["drawdown_pct"], 0,
        color="red", alpha=0.25, label="Drawdown %"
    )
    ax3.set_ylabel("Portfolio Value (USD)", color="#2ca02c")
    ax3b.set_ylabel("Drawdown (%)", color="red")
    ax3b.set_ylim(bottom=-50)

    # Annotation box
    ann_text = (
        f"Ann. Return: {metrics['ann_return_pct']:.1f}%\n"
        f"Sharpe:      {metrics['sharpe_ratio']:.2f}\n"
        f"Sortino:     {metrics['sortino_ratio']:.2f}\n"
        f"Max DD:      {metrics['max_drawdown_pct']:.1f}%\n"
        f"Win Rate:    {metrics['win_rate_pct']:.1f}%\n"
        f"# Trades:    {int(metrics['n_trades'])}"
    )
    ax3.text(
        0.02, 0.97, ann_text,
        transform=ax3.transAxes,
        va="top", ha="left",
        fontsize=8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.8),
    )
    ax3.set_title("Equity Curve and Drawdown")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.grid(alpha=0.3)

    # ── Panel 4: Trade P&L distribution ──────────────────────────────
    ax4 = axes[3]
    if trade_log:
        pnls = [t["net_pnl"] for t in trade_log]
        colours = ["green" if p > 0 else "red" for p in pnls]
        ax4.bar(range(len(pnls)), pnls, color=colours, alpha=0.7, width=0.8)
        ax4.axhline(0, color="black", lw=0.8)
        ax4.axhline(np.mean(pnls), color="blue", lw=1, ls="--",
                    label=f"Mean P&L: ${np.mean(pnls):,.0f}")
        ax4.set_xlabel("Trade #")
        ax4.set_ylabel("Net P&L (USD)")
        ax4.set_title("Per-Trade Net P&L (after commission + slippage)")
        ax4.legend(fontsize=8)
        ax4.grid(alpha=0.3)
    else:
        ax4.text(0.5, 0.5, "No completed trades", ha="center", va="center")
        ax4.set_title("Per-Trade Net P&L")

    # Format x-axes
    for ax in [ax1, ax2, ax3]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart saved → {save_path}")


# =============================================================================
# SECTION 9 — MAIN ENTRY POINT
# =============================================================================

def run_framework(
    start:          str   = "2013-01-01",
    end:            str   = "2019-12-31",
    initial_cash:   float = 100_000.0,
    risk_free_rate: float = 0.02,          # ~2013-2019 average US 3M T-bill
    save_chart:     bool  = True,
    chart_path:     str   = "/mnt/user-data/outputs/volatility_framework_results.png",
) -> Dict:
    """
    End-to-end execution of the Triple-Model Volatility Framework.

    Returns
    -------
    dict with keys: df, equity_df, metrics, trade_log
    """

    sep = "=" * 70
    print(sep)
    print("  TRIPLE-MODEL VOLATILITY TRADING FRAMEWORK  v2.0")
    print(sep)
    print(f"  Period        : {start}  →  {end}")
    print(f"  Initial cash  : ${initial_cash:,.0f}")
    print(f"  Risk-free rate: {risk_free_rate*100:.1f}%")
    print(sep)

    # ── 1. Data ───────────────────────────────────────────────────────
    print("\n[1/5] Loading data …")
    spx, vix = load_data(start=start, end=end)
    print(f"  {len(spx)} trading days loaded.")

    # ── 2. Signal generation ─────────────────────────────────────────
    print("\n[2/5] Generating signals …")
    framework = TripleModelVolatilityFramework(
        garch_threshold_pct = 5.0,
        vote_threshold      = 2,
        garch_lookback      = 252,
        vix_lookback        = 63,
        bb_period           = 20,
        bb_num_std          = 2.0,
        bb_high_bw          = 0.40,
        bb_low_bw           = 0.15,
    )
    df = framework.run(spx, vix)

    sig_counts = df["combined_signal"].value_counts()
    print(f"  LONG signals  : {sig_counts.get(1, 0)}")
    print(f"  SHORT signals : {sig_counts.get(-1, 0)}")
    print(f"  NEUTRAL bars  : {sig_counts.get(0, 0)}")

    # ── 3. Backtest ───────────────────────────────────────────────────
    print("\n[3/5] Running backtest …")
    engine = VIXFuturesBacktest(
        initial_cash             = initial_cash,
        commission_per_rt        = 4.0,
        slippage_per_contract    = 50.0,
        max_hold_days            = 10,
    )
    equity_df, trade_log = engine.run(df)
    print(f"  Completed trades: {len(trade_log)}")

    # ── 4. Performance metrics ───────────────────────────────────────
    print("\n[4/5] Computing performance metrics …")
    metrics = compute_performance_metrics(
        equity_df, trade_log, initial_cash, risk_free_rate
    )

    print(f"\n{sep}")
    print("  PERFORMANCE SUMMARY")
    print(sep)
    print(f"  Initial capital       : ${metrics['initial_cash_usd']:>12,.2f}")
    print(f"  Final equity          : ${metrics['final_equity_usd']:>12,.2f}")
    print(f"  Total return          : {metrics['total_return_pct']:>+11.2f}%")
    print(f"  Annualised return     : {metrics['ann_return_pct']:>+11.2f}%")
    print(f"  Annualised volatility : {metrics['ann_volatility_pct']:>11.2f}%")
    print(f"  Sharpe ratio          : {metrics['sharpe_ratio']:>11.2f}")
    print(f"  Sortino ratio         : {metrics['sortino_ratio']:>11.2f}")
    print(f"  Max drawdown          : {metrics['max_drawdown_pct']:>11.2f}%")
    print(f"  Calmar ratio          : {metrics['calmar_ratio']:>11.2f}")
    print(f"  ─────────────────────────────────────────")
    print(f"  Total trades          : {int(metrics['n_trades']):>11}")
    print(f"  Win rate              : {metrics['win_rate_pct']:>11.1f}%")
    print(f"  Avg win               : ${metrics['avg_win_usd']:>11,.2f}")
    print(f"  Avg loss              : ${metrics['avg_loss_usd']:>11,.2f}")
    print(f"  Profit factor         : {metrics['profit_factor']:>11.2f}")
    print(f"  Avg holding period    : {metrics['avg_hold_days']:>11.1f} days")
    print(f"  Total net P&L         : ${metrics['total_net_pnl_usd']:>11,.2f}")
    print(sep)

    # ── 5. Plot ───────────────────────────────────────────────────────
    if save_chart:
        print("\n[5/5] Generating charts …")
        import os
        os.makedirs(os.path.dirname(chart_path), exist_ok=True)
        plot_results(df, equity_df, metrics, trade_log, save_path=chart_path)

    print("\n  Framework execution complete.")
    print(sep)

    return {
        "df":        df,
        "equity_df": equity_df,
        "metrics":   metrics,
        "trade_log": trade_log,
    }


# =============================================================================
# EXECUTION
# =============================================================================

if __name__ == "__main__":
    results = run_framework(
        start          = "2013-01-01",
        end            = "2019-12-31",
        initial_cash   = 100_000.0,
        risk_free_rate = 0.02,
        save_chart     = True,
    )
