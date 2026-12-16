"""FastAPI application entrypoint."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.endpoints import system
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.db.postgres import create_database

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)

    db = create_database(settings)
    await db.open(wait=False)
    app.state.db = db
    logger.info("API started (env=%s, backend=postgresql)", settings.app_env)
    try:
        yield
    finally:
        await db.close()
        logger.info("API stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(
        title="LoksewaAI",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if cfg.expose_api_docs else None,
        redoc_url="/redoc" if cfg.expose_api_docs else None,
        openapi_url="/openapi.json" if cfg.expose_api_docs else None,
    )
    app.include_router(system.probes)
    app.include_router(api_router)
    return app


app = create_app()
