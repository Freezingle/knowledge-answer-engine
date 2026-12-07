"""Seed MongoDB with questions from the question-bank PDF and enqueue generation jobs.

Usage::

    python -m app.ingestion.seed                       # docs/QuestionBankPSC.pdf
    python -m app.ingestion.seed --dry-run             # parse and report only
    python -m app.ingestion.seed --text dump.txt       # pre-extracted text

Idempotent: questions are keyed by a content hash, and a job is only inserted if the
question does not already have one. Re-running never duplicates work.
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
from app.ingestion.parser import extract_text_from_pdf, parse_question_bank

logger = logging.getLogger(__name__)

DEFAULT_PDF = "docs/QuestionBankPSC.pdf"

# Long answers are slower and less numerous; feed them first so the stronger model's
# daily quota is used on the harder work early.
_JOB_PRIORITY = {schema.QUESTION_TYPE_LONG: 0, schema.QUESTION_TYPE_SHORT: 1}


async def seed(db, questions: list, *, dry_run: bool) -> dict[str, int]:
    now = datetime.now(UTC)
    stats = {"questions_inserted": 0, "questions_existing": 0, "jobs_inserted": 0}

    for question in questions:
        key = question.question_key
        document = {
            "question_key": key,
            "section": question.section,
            "subject_no": question.subject_no,
            "subject": question.subject,
            "topic": question.topic,
            "question_type": question.question_type,
            "marks": question.marks,
            "number": question.number,
            "text": question.text,
            "status": schema.QUESTION_STATUS_QUEUED,
            "source": "docs/QuestionBankPSC.pdf",
            "created_at": now,
            "updated_at": now,
        }

        if dry_run:
            stats["questions_inserted"] += 1
            continue

        question_result = await db[schema.QUESTIONS].update_one(
            {"question_key": key},
            {"$setOnInsert": document},
            upsert=True,
        )
        if question_result.upserted_id is None:
            stats["questions_existing"] += 1
        else:
            stats["questions_inserted"] += 1
        question_doc = await db[schema.QUESTIONS].find_one({"question_key": key}, {"_id": 1})

        job = {
            "question_key": key,
            "question_id": question_doc["_id"],
            "question_type": question.question_type,
            "status": schema.JOB_STATUS_PENDING,
            "priority": _JOB_PRIORITY.get(question.question_type, 9),
            "attempts": 0,
            "available_at": now,
            "lease_owner": None,
            "lease_expires_at": None,
            "last_error": None,
            "created_at": now,
            "updated_at": now,
            "finished_at": None,
        }
        job_result = await db[schema.JOBS].update_one(
            {"question_key": key},
            {"$setOnInsert": job},
            upsert=True,
        )
        if job_result.upserted_id is not None:
            stats["jobs_inserted"] += 1

    return stats


def _load_text(pdf_path: str, text_path: str | None) -> str:
    if text_path:
        with open(text_path, encoding="utf-8") as handle:
            return handle.read()
    return extract_text_from_pdf(pdf_path)


async def _main(args: argparse.Namespace) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    text = _load_text(args.pdf, args.text)
    parsed = parse_question_bank(text)
    counts = parsed.counts()
    print(f"Parsed {counts['total']} questions ({counts['short']} short, {counts['long']} long)")
    for warning in parsed.warnings:
        print(f"WARNING: {warning}")

    if args.dry_run:
        for question in parsed.questions[: args.show]:
            print(
                f"[{question.section}] {question.topic} "
                f"{question.question_type}#{question.number}: {question.text[:100]}"
            )
        if len(parsed.questions) > args.show:
            print(f"... {len(parsed.questions) - args.show} more")
        await seed(None, parsed.questions, dry_run=True)  # validates the dry-run path
        return

    client = create_client(settings)
    try:
        db = get_database(client, settings)
        await schema.ensure_schema(db)
        stats = await seed(db, parsed.questions, dry_run=False)
        print(
            f"Questions: +{stats['questions_inserted']} new, "
            f"{stats['questions_existing']} already present. "
            f"Jobs: +{stats['jobs_inserted']} queued."
        )
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="Path to the question-bank PDF")
    parser.add_argument("--text", default=None, help="Use a pre-extracted text dump instead")
    parser.add_argument("--dry-run", action="store_true", help="Parse only, do not write")
    parser.add_argument("--show", type=int, default=5, help="Questions to print on dry run")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
