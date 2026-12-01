"""Tests for causal zero-lookahead invariants, survivorship handling, leakage guards, and QuantLab APIs."""

import copy

from fastapi.testclient import TestClient

from quantlab.analytics import classify_market_regimes_causal
from quantlab.backtester import run_event_driven_backtest
from quantlab.data import build_default_universe
from quantlab.main import create_app
from quantlab.models import BacktestRequest, RegimeRequest


def test_zero_lookahead_bias_invariant() -> None:
    """Perturbing future bars > T must NOT alter any signal or fill up to bar T."""
    u1 = build_default_universe()
    u2 = copy.deepcopy(u1)

    cutoff = 200
    # Inject extreme future crash after bar 200 in u2
    df2 = u2["SYN_TECH_B"].df
    df2.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 0.25

    req = BacktestRequest(strategy="mean_reversion", symbols=["SYN_TECH_B"])
    r1 = run_event_driven_backtest(u1, req)
    r2 = run_event_driven_backtest(u2, req)

    # Every trade filled strictly at or before cutoff must be identical
    t1 = [tr for tr in r1.trades if tr["fill_bar"] <= cutoff]
    t2 = [tr for tr in r2.trades if tr["fill_bar"] <= cutoff]
    assert t1 == t2
    assert r1.equity_curve[:cutoff] == r2.equity_curve[:cutoff]


def test_survivorship_delisting_and_zero_leakage_regimes() -> None:
    universe = build_default_universe()
    # Force an entry signal at bar 377 so a live position is held into the delisting bar 379
    universe["SYN_DELIST"].df.loc[377:379, "close"] *= 0.80
    res = run_event_driven_backtest(
        universe,
        BacktestRequest(strategy="mean_reversion", symbols=["SYN_DELIST"], lookback=10, entry_z=0.5),
    )
    assert any(tr["side"] == "DELIST_EXIT" for tr in res.trades)

    # Zero train-test leakage: mutating test split does not alter in-sample regime classifications
    u_mut = copy.deepcopy(universe)
    df_mut = u_mut["SYN_SPY"].df
    n = len(df_mut)
    df_mut.loc[int(n * 0.7) :, "close"] *= 3.0

    reg1 = classify_market_regimes_causal(universe, RegimeRequest(symbol="SYN_SPY", train_ratio=0.65))
    reg2 = classify_market_regimes_causal(u_mut, RegimeRequest(symbol="SYN_SPY", train_ratio=0.65))
    assert reg1["zero_leakage_verified"] is True
    assert reg1["cluster_volatility_ann"] == reg2["cluster_volatility_ann"]


def test_quantlab_full_api_workflows() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert len(client.get("/api/v1/universe").json()["assets"]) >= 7

        bt = client.post(
            "/api/v1/backtest",
            json={"strategy": "momentum", "symbols": ["SYN_TECH_A", "SYN_SPY"], "commission_bps": 5, "slippage_bps": 3},
        )
        assert bt.status_code == 200
        assert bt.json()["is_simulated"] is True
        assert bt.json()["metrics"]["total_friction_usd"] >= 0.0

        sa = client.post("/api/v1/stat-arb", json={"symbol_y": "SYN_CHIP_A", "symbol_x": "SYN_CHIP_B"})
        assert sa.status_code == 200
        assert sa.json()["hedge_ratio_beta"] > 0.5

        wf = client.post("/api/v1/walk-forward", json={"strategy": "momentum", "symbol": "SYN_SPY", "n_splits": 3})
        assert wf.status_code == 200
        assert len(wf.json()["folds"]) >= 2

        po = client.post("/api/v1/portfolio/optimize", json={"method": "risk_parity"})
        assert po.status_code == 200
        assert abs(sum(po.json()["weights"].values()) - 100.0) < 0.2

        mc = client.post("/api/v1/monte-carlo", json={"strategy": "momentum", "symbol": "SYN_SPY", "simulations": 100})
        assert mc.status_code == 200
        assert mc.json()["cvar_95_pct"] <= mc.json()["var_95_pct"]

        # Paper trading buy + step + sell
        buy = client.post("/api/v1/paper/order", json={"symbol": "SYN_SPY", "side": "buy", "quantity": 10})
        assert buy.status_code == 200
        assert len(buy.json()["positions"]) == 1
        step = client.post("/api/v1/paper/step?bars=5")
        assert step.status_code == 200
