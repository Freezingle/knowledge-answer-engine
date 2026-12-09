"""Generate one short and one long sample answer without touching MongoDB.

Usage::

    python -m app.worker.sample                    # writes sample_answers.txt
    python -m app.worker.sample --out check.txt
    python -m app.worker.sample --text dump.txt

This is a pre-deployment smoke test: it uses the same prompts, models, request
settings, and document shapes as the worker, then prints/writes the exact documents
that would have been persisted, plus the rendered prompt and readable answer. It only
reads configuration and the PDF; no database connection is made and nothing is stored.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import socket
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from bson import ObjectId

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db import schema
from app.ingestion.parser import extract_text_from_pdf, parse_question_bank
from app.worker.gemini import GeminiClient, RetryableGeminiError, TimeoutGeminiError
from app.worker.prompts import PromptStore
from app.worker.scheduler import category_limits

logger = logging.getLogger(__name__)

DEFAULT_PDF = "docs/QuestionBankPSC.pdf"
DEFAULT_OUT = "sample_answers.txt"


def _json(document: Any) -> str:
    return json.dumps(document, indent=2, default=str, ensure_ascii=False)


def _pick(questions: list, question_type: str):
    return next((q for q in questions if q.question_type == question_type), None)


def _build_documents(
    *,
    question,
    answer_text: str,
    model: str,
    prompt_version: str,
    prompt_tokens: int,
    candidate_tokens: int,
    thoughts_tokens: int,
    total_tokens: int,
    finish_reason: str | None,
    duration_ms: float,
    started_at: datetime,
    finished_at: datetime,
    settings,
    worker_id: str,
) -> dict[str, Any]:
    """Mirror exactly what the seed and pipeline write to MongoDB."""
    question_id = ObjectId()
    day = finished_at.strftime("%Y-%m-%d")
    priority = 0 if question.question_type == schema.QUESTION_TYPE_LONG else 1

    question_doc = {
        "_id": question_id,
        "question_key": question.question_key,
        "section": question.section,
        "subject_no": question.subject_no,
        "subject": question.subject,
        "topic": question.topic,
        "question_type": question.question_type,
        "marks": question.marks,
        "number": question.number,
        "text": question.text,
        "status": schema.QUESTION_STATUS_ANSWERED,
        "source": DEFAULT_PDF,
        "created_at": started_at,
        "updated_at": finished_at,
    }
    job_doc = {
        "_id": ObjectId(),
        "question_key": question.question_key,
        "question_id": question_id,
        "question_type": question.question_type,
        "status": schema.JOB_STATUS_DONE,
        "priority": priority,
        "attempts": 1,
        "available_at": started_at,
        "lease_owner": None,
        "lease_expires_at": None,
        "last_error": None,
        "created_at": started_at,
        "updated_at": finished_at,
        "finished_at": finished_at,
    }
    answer_doc = {
        "_id": ObjectId(),
        "question_key": question.question_key,
        "question_id": question_id,
        "question_type": question.question_type,
        "section": question.section,
        "subject_no": question.subject_no,
        "subject": question.subject,
        "topic": question.topic,
        "question": question.text,
        "model": model,
        "prompt_version": prompt_version,
        "content": answer_text,
        "word_count": len(answer_text.split()),
        "char_count": len(answer_text),
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "candidate_tokens": candidate_tokens,
            "thoughts_tokens": thoughts_tokens,
            "total_tokens": total_tokens,
        },
        "attempts": 1,
        "duration_ms": duration_ms,
        "generated_at": finished_at,
    }
    counter_doc = {
        "_id": f"{question.question_type}:{day}",
        "day": day,
        "category": question.question_type,
        "model": model,
        "requests": 1,
        "succeeded": 1,
        "failed": 0,
        "prompt_tokens": prompt_tokens,
        "candidate_tokens": candidate_tokens,
        "created_at": finished_at,
    }
    plan_doc = {
        "_id": schema.PLAN_DOC_ID,
        "started_at": started_at,
        "deadline_at": started_at + timedelta(days=settings.answer_deadline_days),
        "deadline_days": settings.answer_deadline_days,
        "created_at": started_at,
    }
    worker_doc = {
        "_id": worker_id,
        "host": socket.gethostname(),
        "started_at": started_at,
        "last_seen_at": finished_at,
    }
    return {
        "questions": question_doc,
        "jobs": job_doc,
        "answers": answer_doc,
        "generation_counters": counter_doc,
        "pipeline_state": plan_doc,
        "workers": worker_doc,
    }


async def _generate_one(
    question, settings, gemini: GeminiClient, worker_id: str, *, retries: int = 3
) -> tuple[list[str], bool]:
    limits = category_limits(settings)[question.question_type]
    template = PromptStore().load(limits.prompt_path)
    prompt = template.render(question=question.text, subject=question.subject, topic=question.topic)
    started_at = datetime.now(UTC)

    header = f"{'#' * 78}\n# {question.question_type.upper()} SAMPLE\n# {'#' * 78}"
    lines = [header, "--- rendered prompt ---", prompt, ""]

    result = None
    for attempt in range(1, retries + 1):
        try:
            result = await gemini.generate(
                model=limits.model,
                prompt=prompt,
                max_output_tokens=limits.max_output_tokens,
                temperature=settings.gemini_temperature,
                thinking_level=limits.thinking_level,
            )
            break
        except TimeoutGeminiError as exc:
            # The request may already have used a call, so do not retry it here.
            lines.extend(
                [
                    "--- GENERATION TIMED OUT ---",
                    f"{type(exc).__name__}: {exc} (not retried to save quota)",
                    "",
                    "Re-run this sample later; the worker re-queues timed-out jobs.",
                    "",
                ]
            )
            return lines, False
        except RetryableGeminiError as exc:
            if attempt >= retries:
                lines.extend(
                    [
                        "--- GENERATION FAILED ---",
                        f"{type(exc).__name__}: {exc} (after {attempt} attempts)",
                        "",
                        "No answer document would be written for this question.",
                        "",
                    ]
                )
                return lines, False
            wait = 5 * attempt
            lines.append(f"[attempt {attempt}/{retries} failed: {exc}; retrying in {wait}s]")
            await asyncio.sleep(wait)
        except Exception as exc:
            lines.extend(
                [
                    "--- GENERATION FAILED ---",
                    f"{type(exc).__name__}: {exc}",
                    "",
                    "No answer document would be written for this question.",
                    "",
                ]
            )
            return lines, False
    assert result is not None

    finished_at = datetime.now(UTC)
    duration_ms = round((finished_at - started_at).total_seconds() * 1000, 1)
    documents = _build_documents(
        question=question,
        answer_text=result.text,
        model=result.model,
        prompt_version=template.version,
        prompt_tokens=result.usage.prompt_tokens,
        candidate_tokens=result.usage.candidate_tokens,
        thoughts_tokens=result.usage.thoughts_tokens,
        total_tokens=result.usage.total_tokens,
        finish_reason=result.finish_reason,
        duration_ms=duration_ms,
        started_at=started_at,
        finished_at=finished_at,
        settings=settings,
        worker_id=worker_id,
    )

    lines.append("--- documents that WOULD be stored (MongoDB docs) ---")
    for collection in (
        "questions",
        "jobs",
        "answers",
        "generation_counters",
        "pipeline_state",
        "workers",
    ):
        lines.extend([f"[{collection}]", _json(documents[collection]), ""])

    lines.extend(
        [
            "--- answer (readable) ---",
            result.text,
            "",
            f"finish_reason={result.finish_reason}  words={len(result.text.split())}  "
            f"chars={len(result.text)}  duration_ms={duration_ms}  "
            f"tokens(prompt={result.usage.prompt_tokens}, "
            f"candidate={result.usage.candidate_tokens}, "
            f"thoughts={result.usage.thoughts_tokens}, "
            f"total={result.usage.total_tokens})",
            "",
        ]
    )
    return lines, True


async def _main(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)

    if settings.gemini_api_key is None:
        print("ERROR: GEMINI_API_KEY is not set in the environment/.env")
        return 2

    if args.text:
        text = await asyncio.to_thread(Path(args.text).read_text, encoding="utf-8")
    else:
        text = await asyncio.to_thread(extract_text_from_pdf, args.pdf)
    parsed = parse_question_bank(text)

    selected = []
    if args.type in {"short", "both"}:
        short_question = _pick(parsed.questions, schema.QUESTION_TYPE_SHORT)
        if short_question is None:
            print("ERROR: could not find a short question in the source")
            return 2
        selected.append(short_question)
    if args.type in {"long", "both"}:
        long_question = _pick(parsed.questions, schema.QUESTION_TYPE_LONG)
        if long_question is None:
            print("ERROR: could not find a long question in the source")
            return 2
        selected.append(long_question)

    worker_id = f"{socket.gethostname()}-sample-{uuid.uuid4().hex[:8]}"
    limits = category_limits(settings)
    lines = [
        "=" * 78,
        "LOKSEWA AI - SAMPLE GENERATION REPORT (NO MONGODB WRITES)",
        "=" * 78,
        f"generated_at: {datetime.now(UTC).isoformat()}",
        f"worker_id: {worker_id}",
        f"short model: {limits[schema.QUESTION_TYPE_SHORT].model}",
        f"long model: {limits[schema.QUESTION_TYPE_LONG].model}",
        f"temperature: {settings.gemini_temperature}",
        f"thinking: short={limits[schema.QUESTION_TYPE_SHORT].thinking_level}, "
        f"long={limits[schema.QUESTION_TYPE_LONG].thinking_level}",
        f"deadline days: {settings.answer_deadline_days}",
        f"questions parsed: {parsed.counts()}",
        f"sample type: {args.type}",
        "",
    ]

    gemini = GeminiClient(
        settings.gemini_api_key.get_secret_value(),
        base_url=settings.gemini_base_url,
        timeout_s=args.timeout or settings.gemini_timeout_s,
    )
    ok = True
    try:
        for question in selected:
            section_lines, succeeded = await _generate_one(
                question, settings, gemini, worker_id, retries=args.retries
            )
            ok = ok and succeeded
            lines.extend(section_lines)
    finally:
        await gemini.aclose()

    lines.extend(
        [
            "=" * 78,
            f"RESULT: {'OK' if ok else 'FAILED'}",
            "This report was produced without connecting to MongoDB.",
            "=" * 78,
        ]
    )

    report = "\n".join(lines) + "\n"
    await asyncio.to_thread(Path(args.out).write_text, report, encoding="utf-8")

    print(f"Wrote {args.out} ({len(report)} chars). Result: {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="Question-bank PDF")
    parser.add_argument("--text", default=None, help="Use a pre-extracted text dump instead")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Report file to write")
    parser.add_argument(
        "--type", choices=["short", "long", "both"], default="both", help="Which sample(s)"
    )
    parser.add_argument("--retries", type=int, default=3, help="Retries for 5xx/timeout")
    parser.add_argument(
        "--timeout", type=float, default=None, help="Per-request timeout in seconds"
    )
    raise SystemExit(asyncio.run(_main(parser.parse_args())))


if __name__ == "__main__":
    main()
