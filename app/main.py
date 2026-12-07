"""FastAPI application entrypoint."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.endpoints import system
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.mongodb import create_client, get_database

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)

    client = create_client(settings)
    app.state.mongo_client = client
    app.state.db = get_database(client, settings)
    logger.info("API started (env=%s, db=%s)", settings.app_env, settings.mongodb_db_name)
    try:
        yield
    finally:
        await client.close()
        logger.info("API stopped")


def create_app() -> FastAPI:
    app = FastAPI(title="LoksewaAI", version="0.1.0", lifespan=lifespan)
    app.include_router(system.probes)
    app.include_router(api_router)
    return app


app = create_app()
