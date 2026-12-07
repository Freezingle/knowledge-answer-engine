"""Admin progress report for the answer-generation pipeline.

Read-only operational view: how much of the bank is answered, today's request usage
per category against the configured cap, whether the deadline is at risk, and
the most recent permanently failed jobs.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Query

from app.api.dependencies import AdminOnly, Db, SettingsDep
from app.core.config import Settings
from app.db.schema import (
    ANSWERS,
    GENERATION_COUNTERS,
    JOB_STATUS_FAILED,
    JOB_STATUS_PENDING,
    JOB_STATUS_PROCESSING,
    JOBS,
    PIPELINE_STATE,
    PLAN_DOC_ID,
    QUESTION_STATUS_ANSWERED,
    QUESTION_STATUS_FAILED,
    QUESTION_TYPE_LONG,
    QUESTION_TYPE_SHORT,
    QUESTIONS,
)
from app.worker.scheduler import category_limits, compute_day_plan, days_remaining

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[AdminOnly])

_CATEGORIES = (QUESTION_TYPE_SHORT, QUESTION_TYPE_LONG)


async def _category_report(
    db, settings: Settings, category: str, now: datetime, deadline: datetime | None
) -> dict:
    limits = category_limits(settings)[category]
    total, answered, failed, pending, processing = await asyncio.gather(
        db[QUESTIONS].count_documents({"question_type": category}),
        db[QUESTIONS].count_documents(
            {"question_type": category, "status": QUESTION_STATUS_ANSWERED}
        ),
        db[QUESTIONS].count_documents(
            {"question_type": category, "status": QUESTION_STATUS_FAILED}
        ),
        db[JOBS].count_documents({"question_type": category, "status": JOB_STATUS_PENDING}),
        db[JOBS].count_documents({"question_type": category, "status": JOB_STATUS_PROCESSING}),
    )

    day = now.strftime("%Y-%m-%d")
    counter = await db[GENERATION_COUNTERS].find_one({"day": day, "category": category})

    queued = pending + processing
    if deadline is None:
        deadline_block = {
            "days_left": None,
            "projected_days": None,
            "at_risk": None,
        }
    else:
        plan = compute_day_plan(
            category=category,
            remaining=queued,
            done_today=0,
            days_left=days_remaining(deadline, now),
            daily_cap=limits.requests_per_day,
        )
        deadline_block = {
            "days_left": plan.days_left,
            "projected_days": plan.projected_days,
            "at_risk": plan.at_risk,
        }

    return {
        "model": limits.model,
        "questions": {
            "total": total,
            "answered": answered,
            "failed": failed,
        },
        "queue": {
            "pending": pending,
            "processing": processing,
        },
        "today": {
            "date": day,
            "requests": (counter or {}).get("requests", 0),
            "succeeded": (counter or {}).get("succeeded", 0),
            "failed": (counter or {}).get("failed", 0),
            "prompt_tokens": (counter or {}).get("prompt_tokens", 0),
            "candidate_tokens": (counter or {}).get("candidate_tokens", 0),
            "requests_per_minute": limits.requests_per_minute,
            "daily_cap": limits.requests_per_day,
        },
        "deadline": deadline_block,
    }


async def _failed_jobs(db, limit: int) -> list[dict]:
    cursor = db[JOBS].find({"status": JOB_STATUS_FAILED}).sort("finished_at", -1).limit(limit)
    jobs = await cursor.to_list(length=limit)
    if not jobs:
        return []

    keys = [job["question_key"] for job in jobs]
    question_cursor = db[QUESTIONS].find(
        {"question_key": {"$in": keys}},
        {"question_key": 1, "subject": 1, "topic": 1, "number": 1, "text": 1},
    )
    questions = await question_cursor.to_list(length=len(keys))
    by_key = {question["question_key"]: question for question in questions}

    report = []
    for job in jobs:
        question = by_key.get(job["question_key"], {})
        text = question.get("text") or ""
        report.append(
            {
                "question_key": job["question_key"],
                "question_type": job.get("question_type"),
                "subject": question.get("subject"),
                "topic": question.get("topic"),
                "number": question.get("number"),
                "question_excerpt": text[:200],
                "attempts": job.get("attempts", 0),
                "last_error": job.get("last_error"),
                "finished_at": job.get("finished_at"),
            }
        )
    return report


@router.get("/progress")
async def generation_progress(
    db: Db,
    settings: SettingsDep,
    failed_limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> dict:
    """Generation progress, per-category daily usage, and recent failed jobs."""
    now = datetime.now(UTC)
    plan = await db[PIPELINE_STATE].find_one({"_id": PLAN_DOC_ID})
    deadline = plan.get("deadline_at") if plan else None

    categories = {
        category: await _category_report(db, settings, category, now, deadline)
        for category in _CATEGORIES
    }

    answered = sum(report["questions"]["answered"] for report in categories.values())
    failed = sum(report["questions"]["failed"] for report in categories.values())
    total = sum(report["questions"]["total"] for report in categories.values())
    pending = sum(report["queue"]["pending"] for report in categories.values())
    processing = sum(report["queue"]["processing"] for report in categories.values())

    at_risks = [
        report["deadline"]["at_risk"]
        for report in categories.values()
        if report["deadline"]["at_risk"] is not None
    ]

    return {
        "generated_at": now,
        "deadline": {
            "started_at": plan.get("started_at") if plan else None,
            "deadline_at": deadline,
            "configured_days": settings.answer_deadline_days,
            "days_left": days_remaining(deadline, now) if deadline else None,
            "at_risk": any(at_risks) if at_risks else None,
        },
        "totals": {
            "total_questions": total,
            "answered": answered,
            "failed": failed,
            "pending": pending,
            "processing": processing,
            "percent_complete": round(answered / total * 100, 2) if total else 0.0,
            "answers_stored": await db[ANSWERS].count_documents({}),
        },
        "categories": categories,
        "failed_jobs": await _failed_jobs(db, failed_limit),
    }
