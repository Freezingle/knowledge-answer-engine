"""MongoDB connection helpers (PyMongo's native async client)."""

import logging

from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings

logger = logging.getLogger(__name__)


def create_client(settings: Settings) -> AsyncMongoClient:
    """Create the async client. It connects lazily, on first use.

    tz_aware=True makes every datetime read from MongoDB timezone-aware (UTC), matching
    the convention that all stored timestamps are UTC.
    """
    return AsyncMongoClient(
        settings.mongodb_uri.get_secret_value(),
        tz_aware=True,
        serverSelectionTimeoutMS=settings.mongodb_server_selection_timeout_ms,
        appname="loksewa-ai",
    )


def get_database(client: AsyncMongoClient, settings: Settings) -> AsyncDatabase:
    return client[settings.mongodb_db_name]


async def ping(db: AsyncDatabase) -> bool:
    """Return True if MongoDB answers a ping; never raises."""
    try:
        await db.command("ping")
    except Exception as exc:
        logger.warning("MongoDB ping failed: %s", type(exc).__name__)
        return False
    return True
