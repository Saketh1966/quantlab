"""Reproducible benchmark for QuantLab event-driven backtest, walk-forward, and Monte Carlo speed."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantlab.analytics import run_monte_carlo, run_walk_forward
from quantlab.backtester import run_event_driven_backtest
from quantlab.data import build_default_universe
from quantlab.models import BacktestRequest, MonteCarloRequest, WalkForwardRequest


def main() -> None:
    universe = build_default_universe(n_days=600)

    t0 = time.perf_counter()
    bt = run_event_driven_backtest(
        universe,
        BacktestRequest(strategy="momentum", symbols=["SYN_SPY", "SYN_TECH_A", "SYN_GOLD"]),
    )
    bt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    wf = run_walk_forward(universe, WalkForwardRequest(strategy="momentum", symbol="SYN_SPY", n_splits=4))
    wf_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    t2 = time.perf_counter()
    mc = run_monte_carlo(universe, MonteCarloRequest(strategy="momentum", symbol="SYN_SPY", simulations=500))
    mc_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    print(
        json.dumps(
            {
                "is_simulated": True,
                "bars_per_asset": 600,
                "event_backtest_3_assets_ms": bt_ms,
                "backtest_sharpe": bt.metrics.sharpe_ratio,
                "walk_forward_4_folds_ms": wf_ms,
                "walk_forward_avg_oos_sharpe": wf["avg_oos_sharpe"],
                "monte_carlo_500_paths_ms": mc_ms,
                "mc_var_95_pct": mc["var_95_pct"],
                "mc_cvar_95_pct": mc["cvar_95_pct"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
