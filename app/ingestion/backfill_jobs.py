"""Create jobs for questions in the ``questions`` collection that have none.

Usage::

    python -m app.ingestion.backfill_jobs             # queue missing jobs
    python -m app.ingestion.backfill_jobs --dry-run   # report only, do not write

Useful after questions were inserted directly into MongoDB, or when a job was
deleted while its question remained. The job shape matches ``app.ingestion.seed``
and is keyed by ``question_key``, so re-running is idempotent and never duplicates
a job or resets an existing one.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import UTC, datetime

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db import schema
from app.db.mongodb import create_client, get_database

logger = logging.getLogger(__name__)

# Same priority order as the seeder: long answers first.
_JOB_PRIORITY = {schema.QUESTION_TYPE_LONG: 0, schema.QUESTION_TYPE_SHORT: 1}


async def backfill(db, *, dry_run: bool, now: datetime | None = None) -> dict[str, int]:
    """Queue a job for every question that has no job yet.

    Returns counts: ``questions_total``, ``questions_with_job``,
    ``questions_unsupported_type`` and ``jobs_inserted``.
    """
    now = now or datetime.now(UTC)
    stats = {
        "questions_total": 0,
        "questions_with_job": 0,
        "questions_unsupported_type": 0,
        "jobs_inserted": 0,
    }

    existing_keys = set(await db[schema.JOBS].distinct("question_key"))
    cursor = db[schema.QUESTIONS].find(
        {},
        {
            "question_key": 1,
            "question_type": 1,
            "_id": 1,
        },
    )

    async for question in cursor:
        stats["questions_total"] += 1
        key = question.get("question_key")
        if not key:
            stats["questions_unsupported_type"] += 1
            continue
        if key in existing_keys:
            stats["questions_with_job"] += 1
            continue

        question_type = question.get("question_type")
        if question_type not in _JOB_PRIORITY:
            stats["questions_unsupported_type"] += 1
            continue

        if dry_run:
            stats["jobs_inserted"] += 1
            continue

        job = {
            "question_key": key,
            "question_id": question["_id"],
            "question_type": question_type,
            "status": schema.JOB_STATUS_PENDING,
            "priority": _JOB_PRIORITY[question_type],
            "attempts": 0,
            "available_at": now,
            "lease_owner": None,
            "lease_expires_at": None,
            "last_error": None,
            "created_at": now,
            "updated_at": now,
            "finished_at": None,
        }
        result = await db[schema.JOBS].update_one(
            {"question_key": key},
            {"$setOnInsert": job},
            upsert=True,
        )
        if result.upserted_id is not None:
            stats["jobs_inserted"] += 1
            existing_keys.add(key)

    return stats


async def _main(args: argparse.Namespace) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    client = create_client(settings)
    try:
        db = get_database(client, settings)
        if not args.dry_run:
            await schema.ensure_schema(db)
        stats = await backfill(db, dry_run=args.dry_run)
        print(
            f"Questions: {stats['questions_total']} total, "
            f"{stats['questions_with_job']} already queued, "
            f"{stats['questions_unsupported_type']} skipped (missing key or type). "
            f"Jobs {'would be' if args.dry_run else ''} inserted: "
            f"{stats['jobs_inserted']}."
        )
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report only, do not write")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
