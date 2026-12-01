"""Strictly causal technical & statistical indicators (only using observations <= t)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=window, adjust=False, min_periods=window).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(window=window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def bollinger_zscore(series: pd.Series, window: int = 20) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    return (series - mean) / std.replace(0.0, np.nan)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_prev = (df["high"] - df["close"].shift(1)).abs()
    low_prev = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def rolling_volatility(series: pd.Series, window: int = 20) -> pd.Series:
    log_ret = np.log(series / series.shift(1))
    return log_ret.rolling(window=window, min_periods=window).std(ddof=0) * np.sqrt(252.0)


def ols_hedge_ratio_and_halflife(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float, float]:
    """Estimate OLS hedge ratio (y ~ alpha + beta * x), OU half-life, and ADF-like AR(1) t-stat."""
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    spread = y - (alpha + beta * x)

    # AR(1) regression on delta_spread = lambda * spread_{t-1} + eps for OU half-life & stationarity t-stat
    s_lag = spread[:-1]
    ds = np.diff(spread)
    x_ar = np.column_stack([np.ones_like(s_lag), s_lag])
    ar_coef, *_ = np.linalg.lstsq(x_ar, ds, rcond=None)
    lam = float(ar_coef[1])
    resid = ds - (ar_coef[0] + lam * s_lag)
    se_lam = float(np.sqrt(np.sum(resid**2) / max(1, len(ds) - 2) / max(1e-12, np.sum((s_lag - s_lag.mean()) ** 2))))
    t_stat = lam / max(1e-12, se_lam)

    phi = 1.0 + lam
    if 0.0 < phi < 1.0:
        half_life = float(-np.log(2.0) / np.log(phi))
    else:
        half_life = float("inf")

    return round(alpha, 4), round(beta, 4), round(half_life, 2) if np.isfinite(half_life) else 999.0, round(t_stat, 3)
