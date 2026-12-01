"""FastAPI application for QuantLab research terminal."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from quantlab import __version__
from quantlab.analytics import (
    analyze_stat_arb_pair,
    classify_market_regimes_causal,
    optimize_portfolio,
    run_monte_carlo,
    run_walk_forward,
)
from quantlab.backtester import run_event_driven_backtest
from quantlab.data import build_default_universe, parse_ohlcv_csv
from quantlab.models import (
    BacktestRequest,
    CSVIngestRequest,
    MonteCarloRequest,
    PaperOrderRequest,
    PortfolioOptRequest,
    RegimeRequest,
    StatArbRequest,
    WalkForwardRequest,
)
from quantlab.paper_trader import PaperTradingDesk


def create_app() -> FastAPI:
    universe = build_default_universe()
    paper_desk = PaperTradingDesk(universe)

    app = FastAPI(
        title="QuantLab",
        description="Event-driven quantitative research & strategy backtesting terminal.",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "assets": len(universe)}

    @app.get("/api/v1/universe")
    async def list_universe() -> dict[str, Any]:
        return {
            "assets": [
                {
                    "symbol": e.symbol,
                    "description": e.description,
                    "bars": len(e.df),
                    "start_date": str(e.df["date"].iloc[0]),
                    "end_date": str(e.df["date"].iloc[-1]),
                    "is_synthetic": e.is_synthetic,
                    "delisted_bar": e.delisted_bar,
                }
                for e in universe.values()
            ]
        }

    @app.post("/api/v1/data/ingest-csv")
    async def ingest_csv(body: CSVIngestRequest) -> dict[str, Any]:
        try:
            entry = parse_ohlcv_csv(body.symbol, body.csv_text)
            universe[entry.symbol] = entry
            return {"symbol": entry.symbol, "bars": len(entry.df)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/backtest")
    async def backtest(body: BacktestRequest) -> dict[str, Any]:
        try:
            return run_event_driven_backtest(universe, body).model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/walk-forward")
    async def walk_forward(body: WalkForwardRequest) -> dict[str, Any]:
        try:
            return run_walk_forward(universe, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/stat-arb")
    async def stat_arb(body: StatArbRequest) -> dict[str, Any]:
        try:
            return analyze_stat_arb_pair(universe, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/regimes")
    async def regimes(body: RegimeRequest) -> dict[str, Any]:
        try:
            return classify_market_regimes_causal(universe, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/portfolio/optimize")
    async def portfolio_opt(body: PortfolioOptRequest) -> dict[str, Any]:
        try:
            return optimize_portfolio(universe, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/monte-carlo")
    async def monte_carlo(body: MonteCarloRequest) -> dict[str, Any]:
        try:
            return run_monte_carlo(universe, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/paper")
    async def paper_state() -> dict[str, Any]:
        return paper_desk.snapshot()

    @app.post("/api/v1/paper/order")
    async def paper_order(body: PaperOrderRequest) -> dict[str, Any]:
        try:
            return paper_desk.submit_order(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/paper/step")
    async def paper_step(bars: int = 5) -> dict[str, Any]:
        return paper_desk.advance_ticks(bars=bars)

    dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
