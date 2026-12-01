"""Pydantic schemas for QuantLab data, backtests, stat-arb, ML regimes, portfolio opt, and paper trading."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class BacktestRequest(BaseModel):
    strategy: Literal["mean_reversion", "momentum", "stat_arb"] = "mean_reversion"
    symbols: list[str] = Field(default_factory=lambda: ["SYN_TECH_A", "SYN_TECH_B"])
    initial_capital: float = Field(default=100_000.0, gt=100.0)
    commission_bps: float = Field(default=5.0, ge=0.0, le=100.0)
    slippage_bps: float = Field(default=3.0, ge=0.0, le=100.0)
    lookback: int = Field(default=20, ge=5, le=120)
    entry_z: float = Field(default=1.5, ge=0.3, le=4.0)
    fast_window: int = Field(default=10, ge=3, le=60)
    slow_window: int = Field(default=30, ge=10, le=200)
    include_delisted_asset: bool = False


class WalkForwardRequest(BaseModel):
    strategy: Literal["mean_reversion", "momentum"] = "mean_reversion"
    symbol: str = "SYN_SPY"
    n_splits: int = Field(default=4, ge=2, le=8)
    commission_bps: float = Field(default=5.0, ge=0.0)
    slippage_bps: float = Field(default=3.0, ge=0.0)


class StatArbRequest(BaseModel):
    symbol_y: str = "SYN_CHIP_A"
    symbol_x: str = "SYN_CHIP_B"
    lookback: int = Field(default=30, ge=10, le=120)
    entry_z: float = Field(default=1.75, ge=0.5, le=4.0)


class RegimeRequest(BaseModel):
    symbol: str = "SYN_SPY"
    train_ratio: float = Field(default=0.65, ge=0.3, le=0.85)
    n_regimes: int = Field(default=3, ge=2, le=4)


class PortfolioOptRequest(BaseModel):
    symbols: list[str] = Field(default_factory=lambda: ["SYN_SPY", "SYN_TECH_A", "SYN_CHIP_A", "SYN_GOLD"])
    method: Literal["max_sharpe", "min_variance", "risk_parity"] = "max_sharpe"
    train_ratio: float = Field(default=0.7, ge=0.4, le=0.9)


class MonteCarloRequest(BaseModel):
    strategy: Literal["mean_reversion", "momentum"] = "momentum"
    symbol: str = "SYN_SPY"
    simulations: int = Field(default=500, ge=50, le=2000)
    horizon_days: int = Field(default=126, ge=20, le=504)
    block_size: int = Field(default=10, ge=1, le=30)


class PaperOrderRequest(BaseModel):
    symbol: str
    side: Literal["buy", "sell"]
    quantity: float = Field(gt=0.0)


class CSVIngestRequest(BaseModel):
    symbol: str = Field(..., min_length=1)
    csv_text: str = Field(..., min_length=10)


class PerformanceMetrics(BaseModel):
    total_return_pct: float
    cagr_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    total_trades: int
    total_friction_usd: float
    benchmark_return_pct: float
    benchmark_sharpe: float
    excess_return_pct: float


class BacktestResult(BaseModel):
    strategy: str
    symbols: list[str]
    is_simulated: bool = True
    disclaimer: str = "Simulated research backtest only; does not represent actual live trading performance."
    bias_guards: dict[str, bool]
    metrics: PerformanceMetrics
    equity_curve: list[dict[str, Any]]
    trades: list[dict[str, Any]]
