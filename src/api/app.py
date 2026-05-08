"""FastAPI application factory for the deepfake detection service."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from prometheus_client import make_asgi_app

from src.api.routes import router


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="Deepfake Detection API")

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/docs")

    app.include_router(router)

    # Mount Prometheus metrics endpoint at /metrics.
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    return app


app = create_app()
