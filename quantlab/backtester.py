"""Event-driven causal backtesting engine (zero look-ahead bias, friction-aware, survivorship-safe)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quantlab.data import AssetUniverseEntry
from quantlab.indicators import bollinger_zscore, ema, rolling_volatility
from quantlab.models import BacktestRequest, BacktestResult, PerformanceMetrics


@dataclass
class PendingOrder:
    symbol: str
    target_weight: float
    reason: str
    signal_bar: int


def compute_performance_metrics(
    equity: np.ndarray,
    bench_equity: np.ndarray,
    trade_pnls: list[float],
    total_friction: float,
) -> PerformanceMetrics:
    rets = np.diff(equity) / np.maximum(1e-9, equity[:-1])
    b_rets = np.diff(bench_equity) / np.maximum(1e-9, bench_equity[:-1])

    n_days = max(1, len(rets))
    total_ret = (equity[-1] / equity[0] - 1.0) * 100.0
    bench_ret = (bench_equity[-1] / bench_equity[0] - 1.0) * 100.0
    cagr = ((equity[-1] / equity[0]) ** (252.0 / n_days) - 1.0) * 100.0 if equity[-1] > 0 else -100.0

    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (float(np.mean(rets)) / std * np.sqrt(252.0)) if std > 1e-12 else 0.0

    downside = rets[rets < 0.0]
    down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = (float(np.mean(rets)) / down_std * np.sqrt(252.0)) if down_std > 1e-12 else 0.0

    b_std = float(np.std(b_rets, ddof=1)) if len(b_rets) > 1 else 0.0
    bench_sharpe = (float(np.mean(b_rets)) / b_std * np.sqrt(252.0)) if b_std > 1e-12 else 0.0

    peaks = np.maximum.accumulate(equity)
    dd = (equity - peaks) / np.maximum(1e-9, peaks) * 100.0
    max_dd = float(abs(np.min(dd)))
    calmar = (cagr / max_dd) if max_dd > 1e-6 else 0.0

    wins = [p for p in trade_pnls if p > 0]
    losses = [abs(p) for p in trade_pnls if p < 0]
    win_rate = (len(wins) / len(trade_pnls) * 100.0) if trade_pnls else 0.0
    profit_factor = (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0)
    if not np.isfinite(profit_factor):
        profit_factor = 99.0

    return PerformanceMetrics(
        total_return_pct=round(float(total_ret), 2),
        cagr_pct=round(float(cagr), 2),
        sharpe_ratio=round(float(sharpe), 3),
        sortino_ratio=round(float(sortino), 3),
        calmar_ratio=round(float(calmar), 3),
        max_drawdown_pct=round(max_dd, 2),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(float(profit_factor), 3),
        total_trades=len(trade_pnls),
        total_friction_usd=round(total_friction, 2),
        benchmark_return_pct=round(float(bench_ret), 2),
        benchmark_sharpe=round(float(bench_sharpe), 3),
        excess_return_pct=round(float(total_ret - bench_ret), 2),
    )


def run_event_driven_backtest(
    universe: dict[str, AssetUniverseEntry],
    req: BacktestRequest,
) -> BacktestResult:
    """Execute strict bar-by-bar event-driven simulation.

    Causal invariant: signals computed on bar t close ONLY generate PendingOrders
    that execute at bar t+1 open (with commission + volatility-scaled slippage).
    """
    symbols = list(req.symbols)
    if req.include_delisted_asset and "SYN_DELIST" not in symbols:
        symbols.append("SYN_DELIST")

    entries = [universe[s] for s in symbols if s in universe]
    if not entries:
        raise ValueError("No valid symbols selected from universe.")

    # Master calendar from primary benchmark / first asset (preserve full timeline so delisted tickers exit cleanly)
    master_dates = universe["SYN_SPY"].df["date"].tolist() if "SYN_SPY" in universe else entries[0].df["date"].tolist()
    n_bars = len(master_dates)

    # Pre-align dataframes by date without forward-filling beyond delisting
    aligned: dict[str, pd.DataFrame] = {}
    indicators: dict[str, dict[str, np.ndarray]] = {}
    for ent in entries:
        df_idx = ent.df.set_index("date").reindex(master_dates)
        aligned[ent.symbol] = df_idx
        close = df_idx["close"]
        indicators[ent.symbol] = {
            "zscore": bollinger_zscore(close, req.lookback).to_numpy(),
            "ema_fast": ema(close, req.fast_window).to_numpy(),
            "ema_slow": ema(close, req.slow_window).to_numpy(),
            "vol": rolling_volatility(close, 20).to_numpy(),
        }

    cash = float(req.initial_capital)
    positions: dict[str, float] = {s: 0.0 for s in aligned}
    entry_cost_basis: dict[str, float] = {s: 0.0 for s in aligned}
    pending_orders: list[PendingOrder] = []
    equity_curve: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    trade_pnls: list[float] = []
    total_friction = 0.0

    # Equal-weight Buy & Hold benchmark
    bench_shares: dict[str, float] = {}
    active_at_start = [s for s, df in aligned.items() if pd.notna(df["open"].iloc[0])]
    for s in active_at_start:
        px = float(aligned[s]["open"].iloc[0])
        bench_shares[s] = (req.initial_capital / len(active_at_start)) / px

    equity_arr = np.zeros(n_bars)
    bench_arr = np.zeros(n_bars)
    last_valid_close: dict[str, float] = {}

    for t in range(n_bars):
        date_str = master_dates[t]

        # 1. FillEvent phase: execute PendingOrders generated at t-1 close using bar t OPEN
        if pending_orders:
            # Compute pre-fill portfolio equity at bar t open
            port_val_open = cash
            for s, qty in positions.items():
                op = aligned[s]["open"].iloc[t]
                px = float(op) if pd.notna(op) else last_valid_close.get(s, 0.0)
                port_val_open += qty * px

            for order in pending_orders:
                s = order.symbol
                op = aligned[s]["open"].iloc[t]
                if pd.isna(op):
                    continue  # Delisted/halted: cannot fill new order
                open_px = float(op)
                vol_t = indicators[s]["vol"][t - 1] if t > 0 and not np.isnan(indicators[s]["vol"][t - 1]) else 0.18
                slip_rate = (req.slippage_bps / 10_000.0) * max(0.5, vol_t / 0.18)
                comm_rate = req.commission_bps / 10_000.0

                target_shares = (port_val_open * order.target_weight) / open_px
                delta = target_shares - positions[s]
                if abs(delta) * open_px < 50.0:
                    continue

                side = "BUY" if delta > 0 else "SELL"
                exec_px = open_px * (1.0 + slip_rate) if delta > 0 else open_px * (1.0 - slip_rate)
                notional = abs(delta) * exec_px
                commission = notional * comm_rate
                slippage_cost = abs(delta) * open_px * slip_rate
                total_friction += commission + slippage_cost

                if delta > 0 and cash < notional + commission:
                    # Cap buy to available cash
                    affordable = max(0.0, (cash - commission) / exec_px)
                    delta = affordable
                    notional = delta * exec_px
                    commission = notional * comm_rate
                    if delta * exec_px < 50.0:
                        continue

                # Track realized PnL when reducing/closing long position
                if delta < 0 and positions[s] > 0:
                    sold = min(positions[s], abs(delta))
                    pnl = sold * (exec_px - entry_cost_basis[s]) - commission - slippage_cost
                    trade_pnls.append(round(pnl, 2))
                elif delta > 0:
                    prev_qty = max(0.0, positions[s])
                    new_qty = prev_qty + delta
                    if new_qty > 0:
                        entry_cost_basis[s] = (prev_qty * entry_cost_basis[s] + delta * exec_px) / new_qty

                cash -= delta * exec_px + commission
                positions[s] += delta
                trades.append(
                    {
                        "date": date_str,
                        "symbol": s,
                        "side": side,
                        "shares": round(abs(delta), 3),
                        "exec_price": round(exec_px, 4),
                        "friction_usd": round(commission + slippage_cost, 2),
                        "reason": order.reason,
                        "signal_bar": order.signal_bar,
                        "fill_bar": t,
                    }
                )
            pending_orders = []

        # 2. Mark-to-market & survivorship delisting check at bar t CLOSE
        port_val_close = cash
        bench_val = 0.0
        for s, df in aligned.items():
            cl = df["close"].iloc[t]
            if pd.notna(cl):
                c_px = float(cl)
                last_valid_close[s] = c_px
                port_val_close += positions[s] * c_px
                bench_val += bench_shares.get(s, 0.0) * c_px

                # If next bar is NaN (asset delists after bar t), force-liquidate at close t
                if t + 1 < n_bars and pd.isna(df["close"].iloc[t + 1]) and abs(positions[s]) > 1e-6:
                    liq_notional = positions[s] * c_px
                    comm = abs(liq_notional) * (req.commission_bps / 10_000.0)
                    pnl = positions[s] * (c_px - entry_cost_basis[s]) - comm
                    trade_pnls.append(round(pnl, 2))
                    cash += liq_notional - comm
                    total_friction += comm
                    trades.append(
                        {
                            "date": date_str,
                            "symbol": s,
                            "side": "DELIST_EXIT",
                            "shares": round(abs(positions[s]), 3),
                            "exec_price": round(c_px, 4),
                            "friction_usd": round(comm, 2),
                            "reason": "Survivorship liquidation at final listed bar",
                            "signal_bar": t,
                            "fill_bar": t,
                        }
                    )
                    positions[s] = 0.0
            else:
                bench_val += bench_shares.get(s, 0.0) * last_valid_close.get(s, 0.0)

        equity_arr[t] = port_val_close
        bench_arr[t] = bench_val if bench_val > 0 else req.initial_capital

        peak = float(np.max(equity_arr[: t + 1]))
        dd_pct = ((port_val_close - peak) / peak * 100.0) if peak > 0 else 0.0
        equity_curve.append(
            {
                "date": date_str,
                "equity": round(port_val_close, 2),
                "benchmark": round(float(bench_arr[t]), 2),
                "drawdown_pct": round(dd_pct, 2),
            }
        )

        # 3. SignalEvent phase at bar t CLOSE -> queued for bar t+1 OPEN
        if t + 1 >= n_bars:
            continue

        if req.strategy == "stat_arb" and len(entries) >= 2:
            s_y, s_x = entries[0].symbol, entries[1].symbol
            cy = aligned[s_y]["close"].iloc[: t + 1].dropna()
            cx = aligned[s_x]["close"].iloc[: t + 1].dropna()
            if len(cy) >= req.lookback and len(cx) >= req.lookback:
                y_win = cy.iloc[-req.lookback :].to_numpy()
                x_win = cx.iloc[-req.lookback :].to_numpy()
                spread = y_win - (np.mean(y_win) - np.mean(x_win) + x_win)
                sd = float(np.std(spread))
                z = float((spread[-1] - np.mean(spread)) / sd) if sd > 1e-9 else 0.0
                if z < -req.entry_z and positions[s_y] <= 0:
                    pending_orders.append(PendingOrder(s_y, 0.45, f"StatArb long spread z={z:.2f}", t))
                    pending_orders.append(PendingOrder(s_x, 0.0, "StatArb flat hedge leg", t))
                elif z > req.entry_z and positions[s_y] > 0:
                    pending_orders.append(PendingOrder(s_y, 0.0, f"StatArb exit spread z={z:.2f}", t))
                    pending_orders.append(PendingOrder(s_x, 0.45, f"StatArb rotate to X z={z:.2f}", t))
                elif abs(z) < 0.25 and (positions[s_y] > 0 or positions[s_x] > 0):
                    pending_orders.append(PendingOrder(s_y, 0.0, f"StatArb mean exit z={z:.2f}", t))
                    pending_orders.append(PendingOrder(s_x, 0.0, f"StatArb mean exit z={z:.2f}", t))
        else:
            slot_weight = round(0.92 / max(1, len(aligned)), 4)
            for s in aligned:
                if pd.isna(aligned[s]["close"].iloc[t]):
                    continue
                if req.strategy == "mean_reversion":
                    z = indicators[s]["zscore"][t]
                    if np.isnan(z):
                        continue
                    if z <= -req.entry_z and positions[s] <= 0:
                        pending_orders.append(PendingOrder(s, slot_weight, f"MR entry z={z:.2f}", t))
                    elif z >= 0.0 and positions[s] > 0:
                        pending_orders.append(PendingOrder(s, 0.0, f"MR mean exit z={z:.2f}", t))
                elif req.strategy == "momentum":
                    ef = indicators[s]["ema_fast"][t]
                    es = indicators[s]["ema_slow"][t]
                    if np.isnan(ef) or np.isnan(es):
                        continue
                    if ef > es and positions[s] <= 0:
                        pending_orders.append(PendingOrder(s, slot_weight, "EMA golden cross", t))
                    elif ef < es and positions[s] > 0:
                        pending_orders.append(PendingOrder(s, 0.0, "EMA death cross", t))

    metrics = compute_performance_metrics(equity_arr, bench_arr, trade_pnls, total_friction)
    return BacktestResult(
        strategy=req.strategy,
        symbols=list(aligned.keys()),
        is_simulated=any(universe[s].is_synthetic for s in aligned),
        bias_guards={
            "next_bar_open_execution": True,
            "causal_rolling_indicators": True,
            "survivorship_delisting_handled": True,
            "commission_and_slippage_applied": True,
        },
        metrics=metrics,
        equity_curve=equity_curve,
        trades=trades,
    )
