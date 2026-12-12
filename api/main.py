"""FastAPI Application Entrypoint for the NEPSE Quantitative Analytics Platform."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.advisor import router as advisor_router
from api.routes.backtest import router as backtest_router
from api.routes.ingest import router as ingest_router
from api.routes.market import router as market_router
from api.routes.scrip import router as scrip_router
from api.routes.signals import router as signals_router
from config.settings import get_settings


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title="NEPSE Quantitative Analytics & Prediction API",
        version="1.0.0",
        description=(
            "Production quantitative backend serving NEPSE market regime diagnostics, "
            "calibrated 5-day ensemble signals with TreeSHAP explanations, and "
            "NEPSE-friction T+2 backtesting."
        ),
    )

    origins = [
        origin.strip()
        for origin in settings.cors_origins.split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(advisor_router)
    app.include_router(market_router)
    app.include_router(signals_router)
    app.include_router(scrip_router)
    app.include_router(backtest_router)
    app.include_router(ingest_router)

    @app.get("/health", tags=["System"])
    def health_check() -> dict[str, str]:
        return {"status": "ok", "service": "nepse-quant-api"}

    return app


app = create_app()
