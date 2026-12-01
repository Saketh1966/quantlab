"""Synthetic multi-regime market generator (with cointegrated & delisted tickers) and CSV ingestion."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AssetUniverseEntry:
    symbol: str
    description: str
    df: pd.DataFrame
    listed_bar: int = 0
    delisted_bar: int | None = None
    is_synthetic: bool = True


def _generate_ohlcv(
    dates: pd.DatetimeIndex,
    close: np.ndarray,
    vol_scale: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    n = len(close)
    prev = np.concatenate([[close[0]], close[:-1]])
    # Small overnight gap for realistic open != prev close
    gap = rng.normal(0.0, 0.0015, size=n) * vol_scale
    opens = np.maximum(1.0, prev * (1.0 + gap))
    spread = np.abs(rng.normal(0.006, 0.003, size=n)) * vol_scale
    highs = np.maximum(opens, close) * (1.0 + spread)
    lows = np.maximum(0.5, np.minimum(opens, close) * (1.0 - spread))
    volumes = (1_000_000 * (1.0 + 0.5 * vol_scale + np.abs(rng.normal(0, 0.4, size=n)))).astype(int)

    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": np.round(opens, 4),
            "high": np.round(highs, 4),
            "low": np.round(lows, 4),
            "close": np.round(close, 4),
            "volume": volumes,
        }
    )


def build_default_universe(n_days: int = 600, seed: int = 42) -> dict[str, AssetUniverseEntry]:
    """Generate deterministic multi-regime synthetic market series for reproducible research."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)

    # Regime schedule: 0=bull low-vol, 1=sideways mean-reverting, 2=high-vol stress
    regimes = np.zeros(n_days, dtype=int)
    regimes[180:330] = 1
    regimes[330:440] = 2
    regimes[440:] = 0

    drift = np.where(regimes == 0, 0.00055, np.where(regimes == 1, 0.00005, -0.0006))
    vol = np.where(regimes == 0, 0.009, np.where(regimes == 1, 0.012, 0.026))

    # Broad market factor
    mkt_ret = drift + vol * rng.normal(0, 1, size=n_days)
    spy_close = 420.0 * np.exp(np.cumsum(mkt_ret))

    # Tech momentum asset
    tech_ret = 1.25 * mkt_ret + 0.008 * rng.normal(0, 1, size=n_days)
    tech_a_close = 180.0 * np.exp(np.cumsum(tech_ret))

    # Mean-reverting oscillatory asset
    mr_noise = np.zeros(n_days)
    for t in range(1, n_days):
        mr_noise[t] = 0.85 * mr_noise[t - 1] + 0.018 * rng.normal()
    tech_b_close = 110.0 * np.exp(0.00015 * np.arange(n_days) + mr_noise)

    # Cointegrated semiconductor pair (SYN_CHIP_A = 1.6 * SYN_CHIP_B + stationary OU spread)
    chip_b_ret = 0.9 * mkt_ret + 0.01 * rng.normal(0, 1, size=n_days)
    chip_b_close = 95.0 * np.exp(np.cumsum(chip_b_ret))
    ou_spread = np.zeros(n_days)
    for t in range(1, n_days):
        ou_spread[t] = 0.88 * ou_spread[t - 1] + 1.8 * rng.normal()
    chip_a_close = np.maximum(5.0, 1.6 * chip_b_close + 12.0 + ou_spread)

    # Defensive / uncorrelated gold-like hedge
    gold_ret = -0.2 * mkt_ret + 0.008 * rng.normal(0, 1, size=n_days) + 0.00025
    gold_close = 195.0 * np.exp(np.cumsum(gold_ret))

    # Delisted distressed asset (survivorship-bias test ticker: delists at bar 380)
    delist_ret = 0.7 * mkt_ret - 0.0025 + 0.02 * rng.normal(0, 1, size=n_days)
    delist_close = 50.0 * np.exp(np.cumsum(delist_ret))
    delist_df = _generate_ohlcv(dates[:380], delist_close[:380], vol[:380] / 0.01, rng)

    vol_norm = vol / 0.01
    return {
        "SYN_SPY": AssetUniverseEntry("SYN_SPY", "Synthetic Broad Equity Index", _generate_ohlcv(dates, spy_close, vol_norm, rng)),
        "SYN_TECH_A": AssetUniverseEntry("SYN_TECH_A", "Synthetic Momentum Tech Equity", _generate_ohlcv(dates, tech_a_close, vol_norm, rng)),
        "SYN_TECH_B": AssetUniverseEntry("SYN_TECH_B", "Synthetic Mean-Reverting Tech Equity", _generate_ohlcv(dates, tech_b_close, vol_norm, rng)),
        "SYN_CHIP_A": AssetUniverseEntry("SYN_CHIP_A", "Synthetic Semi Leader (Cointegrated Y)", _generate_ohlcv(dates, chip_a_close, vol_norm, rng)),
        "SYN_CHIP_B": AssetUniverseEntry("SYN_CHIP_B", "Synthetic Semi Peer (Cointegrated X)", _generate_ohlcv(dates, chip_b_close, vol_norm, rng)),
        "SYN_GOLD": AssetUniverseEntry("SYN_GOLD", "Synthetic Defensive Hedge Asset", _generate_ohlcv(dates, gold_close, vol_norm, rng)),
        "SYN_DELIST": AssetUniverseEntry(
            "SYN_DELIST",
            "Synthetic Distressed Asset (Delisted Bar 380 — Survivorship Test)",
            delist_df,
            listed_bar=0,
            delisted_bar=379,
        ),
    }


def parse_ohlcv_csv(symbol: str, csv_text: str) -> AssetUniverseEntry:
    """Ingest user-uploaded OHLCV CSV safely and sort chronologically."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"date", "open", "high", "low", "close"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    if "volume" not in df.columns:
        df["volume"] = 100_000
    df = df.sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    if len(df) < 30:
        raise ValueError("Dataset must have at least 30 bars for causal indicators.")
    return AssetUniverseEntry(
        symbol=symbol.upper(),
        description="User-uploaded historical OHLCV dataset",
        df=df[["date", "open", "high", "low", "close", "volume"]],
        is_synthetic=False,
    )
