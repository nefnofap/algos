"""Institutional metric suite. All return-series metrics operate on a daily
equity curve; trade metrics operate on the trade log."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def _daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak


def perf_metrics(equity: pd.Series, rf_annual: float = 0.04) -> dict:
    r = _daily_returns(equity)
    n = len(r)
    yrs = max(n / TRADING_DAYS, 1e-9)
    tot = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / yrs) - 1
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    dd = drawdown_series(equity)
    maxdd = dd.min()
    avgdd = dd[dd < 0].mean() if (dd < 0).any() else 0.0
    pain = dd.abs().mean()                      # pain index = mean DD depth
    ulcer = np.sqrt((dd ** 2).mean())           # ulcer index = RMS DD
    return dict(total_return=tot, cagr=cagr, ann_return=cagr, ann_vol=ann_vol,
                max_drawdown=maxdd, avg_drawdown=avgdd, pain_index=pain,
                ulcer_index=ulcer, n_days=n, years=yrs)


def risk_adjusted(equity: pd.Series, rf_annual: float = 0.04,
                  n_trials: int = 1, sharpe_variance_inflation: bool = True) -> dict:
    r = _daily_returns(equity)
    rf_d = rf_annual / TRADING_DAYS
    ex = r - rf_d
    sd = r.std()
    sharpe = ex.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    downside = r[r < 0].std()
    sortino = ex.mean() / downside * np.sqrt(TRADING_DAYS) if downside and downside > 0 else 0.0
    perf = perf_metrics(equity, rf_annual)
    calmar = perf["cagr"] / abs(perf["max_drawdown"]) if perf["max_drawdown"] < 0 else np.nan

    # Probabilistic & Deflated Sharpe (Bailey & Lopez de Prado)
    sr = ex.mean() / sd if sd > 0 else 0.0   # per-period (daily) Sharpe
    n = len(r)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)     # non-excess kurtosis
    psr = deflated = np.nan
    if n > 10 and sd > 0:
        sr_star = 0.0
        denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
        psr = stats.norm.cdf((sr - sr_star) * np.sqrt(n - 1) / denom)
        # Deflated Sharpe: benchmark SR from multiple-testing under N trials
        if n_trials > 1:
            emc = 0.5772156649
            z1 = stats.norm.ppf(1 - 1.0 / n_trials)
            z2 = stats.norm.ppf(1 - 1.0 / n_trials * np.e ** -1)
            sr0_var = (1 - emc) * z1 + emc * z2
            # variance of SR estimates across trials, proxied by 1/sqrt(n) if unknown
            sr_star_d = sr0_var * (1.0 / np.sqrt(n))
            deflated = stats.norm.cdf((sr - sr_star_d) * np.sqrt(n - 1) / denom)
        else:
            deflated = psr
    return dict(sharpe=sharpe, sortino=sortino, calmar=calmar,
                psr=psr, deflated_sharpe=deflated, daily_sharpe=sr,
                skew=g3, kurtosis=g4)


def trade_stats(trade_log: list[dict]) -> dict:
    if not trade_log:
        return dict(n_trades=0)
    df = pd.DataFrame(trade_log)
    pnl = df["net_pnl"]
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    n = len(df)
    win_rate = len(wins) / n
    avg_w = wins.mean() if len(wins) else 0.0
    avg_l = losses.mean() if len(losses) else 0.0
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.inf
    expectancy = pnl.mean()
    rr = abs(avg_w / avg_l) if avg_l != 0 else np.nan
    # consecutive streaks
    signs = (pnl > 0).astype(int).values
    max_w = max_l = cur_w = cur_l = 0
    for s in signs:
        if s == 1:
            cur_w += 1; cur_l = 0
        else:
            cur_l += 1; cur_w = 0
        max_w = max(max_w, cur_w); max_l = max(max_l, cur_l)
    return dict(n_trades=n, win_rate=win_rate, profit_factor=pf,
                expectancy=expectancy, avg_winner=avg_w, avg_loser=avg_l,
                reward_risk=rr, max_consec_wins=max_w, max_consec_losses=max_l,
                gross_win=wins.sum(), gross_loss=losses.sum(),
                total_net=pnl.sum())


def distribution(equity: pd.Series) -> dict:
    r = _daily_returns(equity)
    return dict(skew=stats.skew(r), kurtosis=stats.kurtosis(r, fisher=True),
                best_day=r.max(), worst_day=r.min(),
                var95=np.percentile(r, 5), cvar95=r[r <= np.percentile(r, 5)].mean())


def benchmark_metrics(equity: pd.Series, bench_prices: pd.Series,
                      rf_annual: float = 0.04) -> dict:
    r = _daily_returns(equity)
    br = bench_prices.pct_change().reindex(r.index).dropna()
    common = r.index.intersection(br.index)
    r2, br2 = r.loc[common], br.loc[common]
    if len(common) < 20 or br2.std() == 0:
        return dict(alpha=np.nan, beta=np.nan, information_ratio=np.nan)
    beta, alpha_d = np.polyfit(br2.values, r2.values, 1)
    alpha_ann = alpha_d * TRADING_DAYS
    active = r2 - br2
    ir = active.mean() / active.std() * np.sqrt(TRADING_DAYS) if active.std() > 0 else np.nan
    corr = np.corrcoef(r2, br2)[0, 1]
    return dict(alpha=alpha_ann, beta=beta, information_ratio=ir, corr_to_spx=corr)


def all_metrics(equity: pd.Series, trade_log: list[dict], bench: pd.Series,
                rf_annual: float = 0.04, n_trials: int = 1) -> dict:
    out = {}
    out.update(perf_metrics(equity, rf_annual))
    out.update(risk_adjusted(equity, rf_annual, n_trials))
    out.update({f"trade_{k}": v for k, v in trade_stats(trade_log).items()})
    out.update({f"dist_{k}": v for k, v in distribution(equity).items()})
    out.update({f"bench_{k}": v for k, v in benchmark_metrics(equity, bench, rf_annual).items()})
    return out
