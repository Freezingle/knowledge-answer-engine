"""Worker entrypoint: ``python -m app.worker.main``.

The process runs three things concurrently until SIGTERM/SIGINT:

* the heartbeat, which keeps this worker visible in the ``workers`` collection,
* the generation runner (``app.worker.runner``) with one independent lane per
  question type (short, long), with Section D picking its prompt by topic,
* a lease janitor that returns jobs from dead workers to the queue.

All state lives in MongoDB, so the process is disposable and can be restarted at any
time; the persisted daily counters make sure a restart never exceeds the provider
quota.
"""

import asyncio
import contextlib
import logging
import signal
import socket
import uuid
from datetime import UTC, datetime

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.db import schema
from app.db.mongodb import create_client, get_database
from app.worker.gemini import GeminiClient
from app.worker.runner import GenerationRunner

logger = logging.getLogger(__name__)

WORKERS_COLLECTION = "workers"


def make_worker_id() -> str:
    return f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"


class Worker:
    """Liveness heartbeat. Disposable: all state lives in MongoDB."""

    def __init__(self, db: AsyncDatabase, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.worker_id = settings.worker_id or make_worker_id()
        self.started_at = datetime.now(UTC)

    async def beat(self) -> None:
        """Upsert this worker's liveness record. Failures are logged, never fatal."""
        try:
            await self.db[WORKERS_COLLECTION].update_one(
                {"_id": self.worker_id},
                {
                    "$set": {
                        "host": socket.gethostname(),
                        "last_seen_at": datetime.now(UTC),
                    },
                    "$setOnInsert": {"started_at": self.started_at},
                },
                upsert=True,
            )
        except Exception as exc:
            logger.warning("Heartbeat failed: %s", type(exc).__name__)

    async def run(self, stop: asyncio.Event) -> None:
        """Beat until ``stop`` is set, then return promptly."""
        logger.info("Worker %s started", self.worker_id)
        interval = self.settings.worker_heartbeat_interval_s
        while not stop.is_set():
            await self.beat()
            # Sleep for one interval, but wake immediately if asked to stop.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=interval)
        logger.info("Worker %s stopping", self.worker_id)


def _install_signal_handlers(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # e.g. Windows
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))


async def _prepare_schema(db: AsyncDatabase, stop: asyncio.Event) -> None:
    """Create indexes, retrying while MongoDB is unavailable at startup."""
    delay = 5.0
    while not stop.is_set():
        try:
            await schema.ensure_schema(db)
            return
        except Exception:
            logger.exception("MongoDB index setup failed; retrying in %.0fs", delay)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=delay)
            delay = min(delay * 2, 60.0)


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    if settings.gemini_api_key is None:
        raise SystemExit("GEMINI_API_KEY is not set; the worker cannot generate answers")

    client = create_client(settings)
    db = get_database(client, settings)
    gemini = GeminiClient(
        settings.gemini_api_key.get_secret_value(),
        base_url=settings.gemini_base_url,
        timeout_s=settings.gemini_timeout_s,
    )
    worker = Worker(db, settings)
    runner = GenerationRunner(db, settings, gemini, worker.worker_id)

    stop = asyncio.Event()
    _install_signal_handlers(asyncio.get_running_loop(), stop)

    try:
        await _prepare_schema(db, stop)
        await asyncio.gather(worker.run(stop), runner.run(stop))
    finally:
        await gemini.aclose()
        await client.close()
        logger.info("Worker stopped")


if __name__ == "__main__":
    asyncio.run(main())
