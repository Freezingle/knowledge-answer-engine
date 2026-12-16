"""Job processing: claim a question, generate an answer, persist it.

The queue lives in PostgreSQL. A claim uses ``FOR UPDATE SKIP LOCKED`` and sets a
lease, so adding more worker processes or lanes never generates the same answer twice.
Answers are upserted by ``question_key``, which makes retries after a crash idempotent.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from app.core.config import Settings
from app.worker.gemini import (
    ConfigurationError,
    FatalGeminiError,
    GeminiClient,
    GenerationResult,
    RateLimitedError,
    RetryableGeminiError,
    TimeoutGeminiError,
    Usage,
)
from app.worker.prompts import PromptStore
from app.worker.scheduler import CategoryLimits, DailyQuota, retry_delay

logger = logging.getLogger(__name__)

OutcomeStatus = Literal["idle", "success", "rate_limited", "config_error", "retry", "failed"]

BATCH_RESPONSE_SCHEMA: dict = {
    "type": "OBJECT",
    "properties": {
        "answers": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "question_key": {"type": "STRING"},
                    "answer": {"type": "STRING"},
                },
                "required": ["question_key", "answer"],
            },
        }
    },
    "required": ["answers"],
}


def _strip_single_placeholders(template_text: str) -> str:
    """Keep role and rules from a master prompt without single-item placeholders."""
    kept = [
        line
        for line in template_text.splitlines()
        if "{{question}}" not in line and "{{subject}}" not in line and "{{topic}}" not in line
    ]
    return "\n".join(kept).strip()


def claim_direction(direction: str) -> str:
    return "reverse" if direction == "reverse" else "forward"


@dataclass
class Outcome:
    status: OutcomeStatus
    delay_s: float = 0.0
    error: str | None = None
    # True when a Gemini request was actually sent. Rate-limit pacing counts these
    # against the hourly batch; cached/idle/unsent outcomes do not.
    sent: bool = False


class AnswerPipeline:
    def __init__(
        self,
        db,
        settings: Settings,
        gemini: GeminiClient,
        prompts: PromptStore,
        worker_id: str,
    ) -> None:
        self.db = db
        self.settings = settings
        self.gemini = gemini
        self.prompts = prompts
        self.worker_id = worker_id

    async def claim(self, category: str, now: datetime):
        return await self.db.claim_job(
            category,
            self.worker_id,
            now + timedelta(seconds=self.settings.worker_job_lease_s),
            now,
            direction=claim_direction(self.settings.worker_claim_direction),
        )

    async def process_one(
        self, limits: CategoryLimits, quota: DailyQuota, now: datetime
    ) -> Outcome:
        job = await self.claim(limits.category, now)
        if job is None:
            return Outcome("idle")

        question = await self.db.get_question(job["question_key"])
        if question is None:
            # No provider request was sent: refund the reserved quota unit.
            await quota.release(now)
            await self._fail_job(job, "question row not found", now)
            return Outcome("failed", error="question not found")

        # Crash recovery: the answer may have been written just before the process died.
        if await self.db.has_answer(job["question_key"]):
            await quota.release(now)
            await self._mark_done(job, now)
            return Outcome("success")

        try:
            template = self.prompts.load(
                limits.prompt_path_for(
                    question.get("topic") or "",
                    question.get("subject") or "",
                    question.get("section") or "",
                )
            )
        except (OSError, ValueError) as exc:
            await quota.release(now)
            await self._fail_job(job, f"prompt error: {exc}", now)
            return Outcome("failed", error=str(exc))

        prompt = template.render(
            question=question["text"],
            subject=question.get("subject") or "",
            topic=question.get("topic") or "",
        )
        started = time.perf_counter()
        try:
            result = await self.gemini.generate(
                model=limits.model,
                prompt=prompt,
                max_output_tokens=limits.max_output_tokens,
                temperature=self.settings.gemini_temperature,
                thinking_level=limits.thinking_level,
            )
        except RateLimitedError as exc:
            await quota.record_failure(now)
            delay = (
                max(60.0, exc.retry_after_s)
                if exc.retry_after_s is not None
                else self.settings.worker_rate_limit_base_s
            )
            # A quota rejection is not the question's fault: refund the attempt and keep
            # the job immediately claimable once the lane wakes from its quota pause.
            await self._requeue(job, str(exc), 0.0, now, refund_attempt=True)
            return Outcome("rate_limited", error=str(exc), delay_s=delay, sent=True)
        except ConfigurationError as exc:
            await quota.record_failure(now)
            delay = 900.0
            await self._requeue(job, str(exc), delay, now, refund_attempt=True)
            return Outcome("config_error", delay_s=delay, error=str(exc), sent=True)
        except TimeoutGeminiError as exc:
            await quota.record_failure(now)
            delay = self.settings.worker_timeout_cooldown_s
            logger.warning(
                "%s question %s timed out; re-queueing in %.0f min instead of "
                "retrying immediately.",
                limits.category,
                job.get("question_key", "")[:12],
                delay / 60,
            )
            await self._requeue(job, str(exc), delay, now)
            return Outcome("retry", delay_s=delay, error=str(exc), sent=True)
        except RetryableGeminiError as exc:
            await quota.record_failure(now)
            delay = retry_delay(job["attempts"], self.settings.worker_retry_base_s)
            await self._requeue(job, str(exc), delay, now)
            return Outcome("retry", delay_s=delay, error=str(exc), sent=True)
        except FatalGeminiError as exc:
            await quota.record_failure(now)
            await self._fail_job(job, str(exc), now)
            return Outcome("failed", error=str(exc), sent=True)

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        finished_at = datetime.now(UTC)
        await self._save_answer(job, question, result, template.version, duration_ms, finished_at)
        await self._mark_done(job, finished_at)
        await quota.record_success(now, result.usage)
        logger.info(
            "Answered %s %s/%s question #%s in %sms (%s)",
            limits.category,
            question.get("subject_no"),
            question.get("topic"),
            question.get("number"),
            duration_ms,
            limits.model,
        )
        return Outcome("success", sent=True)

    async def _save_answer(self, job, question, result, prompt_version, duration_ms, now):
        content = result.text.strip()
        await self.db.save_answer(
            {
                "question_key": job["question_key"],
                "question_id": question.get("id"),
                "question_type": question["question_type"],
                "section": question.get("section"),
                "subject_no": question.get("subject_no"),
                "subject": question.get("subject"),
                "topic": question.get("topic"),
                "question": question.get("text"),
                "model": result.model,
                "prompt_version": prompt_version,
                "content": content,
                "word_count": len(content.split()),
                "char_count": len(content),
                "finish_reason": result.finish_reason,
                "usage": {
                    "prompt_tokens": result.usage.prompt_tokens,
                    "candidate_tokens": result.usage.candidate_tokens,
                    "thoughts_tokens": result.usage.thoughts_tokens,
                    "total_tokens": result.usage.total_tokens,
                },
                "attempts": job.get("attempts", 1),
                "duration_ms": duration_ms,
                "generated_at": now,
            }
        )

    async def _mark_done(self, job, now: datetime) -> None:
        await self.db.mark_job_done(
            job["id"],
            job["question_key"],
            self.settings.worker_quota_owner or self.worker_id,
            now,
        )

    async def _requeue(
        self,
        job,
        error: str,
        delay_s: float,
        now: datetime,
        *,
        refund_attempt: bool = False,
    ) -> None:
        if not refund_attempt and job.get("attempts", 1) >= self.settings.worker_max_attempts:
            await self._fail_job(job, error, now)
            return
        logger.warning(
            "Retrying %s question %s in %.0fs (attempt %s/%s): %s",
            job.get("question_type"),
            job.get("question_key", "")[:12],
            delay_s,
            job.get("attempts", 1),
            self.settings.worker_max_attempts,
            error,
        )
        await self.db.requeue_job(
            job["id"],
            error,
            now + timedelta(seconds=delay_s),
            now,
            refund_attempt=refund_attempt,
        )

    async def _fail_job(self, job, error: str, now: datetime) -> None:
        logger.error(
            "Giving up on %s question %s: %s",
            job.get("question_type"),
            job.get("question_key", "")[:12],
            error,
        )
        await self.db.fail_job(job["id"], job["question_key"], error, now)

    async def process_batch(
        self,
        limits: CategoryLimits,
        quota: DailyQuota,
        now: datetime,
        *,
        batch_size: int = 8,
    ) -> Outcome:
        """Claim up to ``batch_size`` pending jobs and generate all answers in one JSON call."""
        if batch_size <= 1:
            return await self.process_one(limits, quota, now)

        jobs = await self.db.claim_jobs_batch(
            limits.category,
            self.worker_id,
            now + timedelta(seconds=self.settings.worker_job_lease_s),
            now,
            batch_size=batch_size,
            direction=claim_direction(self.settings.worker_claim_direction),
        )
        if not jobs:
            return Outcome("idle")

        questions_by_key = await self.db.get_questions_by_keys([j["question_key"] for j in jobs])
        to_generate: list[tuple[dict, dict]] = []
        for job in jobs:
            key = job["question_key"]
            question = questions_by_key.get(key)
            if question is None:
                await self._fail_job(job, "question row not found", now)
                continue
            if await self.db.has_answer(key):
                await self._mark_done(job, now)
                continue
            to_generate.append((job, question))

        if not to_generate:
            await quota.release(now)
            return Outcome("success")

        # Each prompt template has its own rubric (e.g. Section D proposals vs essays
        # vs case studies). If a claimed batch spans multiple prompts, run the largest
        # single-prompt group in this call and release the rest immediately.
        grouped: dict[str, list[tuple[dict, dict]]] = {}
        for job, question in to_generate:
            p_path = limits.prompt_path_for(
                question.get("topic") or "",
                question.get("subject") or "",
                question.get("section") or "",
            )
            grouped.setdefault(p_path, []).append((job, question))

        chosen_path = max(grouped, key=lambda path: len(grouped[path]))
        chosen_items = grouped[chosen_path]
        for other_path, skipped in grouped.items():
            if other_path != chosen_path:
                for job, _ in skipped:
                    await self._requeue(
                        job,
                        "requeued: mixed prompt group in batch",
                        0.0,
                        now,
                        refund_attempt=True,
                    )
        to_generate = chosen_items

        try:
            template = self.prompts.load(chosen_path)
        except (OSError, ValueError) as exc:
            await quota.release(now)
            for job, _q in to_generate:
                await self._fail_job(job, f"prompt error: {exc}", now)
            return Outcome("failed", error=str(exc))

        rules = _strip_single_placeholders(template.text)
        items_block = "\n\n".join(
            f"[{idx + 1}] question_key={q['question_key']}\n"
            f"Subject: {q.get('subject') or ''}\n"
            f"Topic: {q.get('topic') or ''}\n"
            f"Question: {q['text']}"
            for idx, (_job, q) in enumerate(to_generate)
        )
        prompt = (
            f"{rules}\n\n"
            f"Generate an independent, complete model answer for EACH of the {len(to_generate)} "
            f"questions below, strictly following all rules above for every answer.\n"
            f"Return valid JSON matching the schema with the exact question_key for each item.\n\n"
            f"Questions:\n{items_block}"
        )

        started = time.perf_counter()
        try:
            result = await self.gemini.generate(
                model=limits.model,
                prompt=prompt,
                max_output_tokens=max(limits.max_output_tokens, 8192),
                temperature=self.settings.gemini_temperature,
                thinking_level=limits.thinking_level,
                response_mime_type="application/json",
                response_schema=BATCH_RESPONSE_SCHEMA,
            )
        except RateLimitedError as exc:
            await quota.record_failure(now)
            delay = (
                max(60.0, exc.retry_after_s)
                if exc.retry_after_s is not None
                else self.settings.worker_rate_limit_base_s
            )
            for job, _ in to_generate:
                await self._requeue(job, str(exc), 0.0, now, refund_attempt=True)
            return Outcome("rate_limited", error=str(exc), delay_s=delay, sent=True)
        except ConfigurationError as exc:
            await quota.record_failure(now)
            delay = 900.0
            for job, _ in to_generate:
                await self._requeue(job, str(exc), delay, now, refund_attempt=True)
            return Outcome("config_error", delay_s=delay, error=str(exc), sent=True)
        except TimeoutGeminiError as exc:
            await quota.record_failure(now)
            delay = self.settings.worker_timeout_cooldown_s
            for job, _ in to_generate:
                await self._requeue(job, str(exc), delay, now)
            return Outcome("retry", delay_s=delay, error=str(exc), sent=True)
        except RetryableGeminiError as exc:
            await quota.record_failure(now)
            delay = retry_delay(
                max(j["attempts"] for j, _ in to_generate),
                self.settings.worker_retry_base_s,
            )
            for job, _ in to_generate:
                await self._requeue(job, str(exc), delay, now)
            return Outcome("retry", delay_s=delay, error=str(exc), sent=True)
        except FatalGeminiError as exc:
            await quota.record_failure(now)
            for job, _ in to_generate:
                await self._fail_job(job, str(exc), now)
            return Outcome("failed", error=str(exc), sent=True)

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        finished_at = datetime.now(UTC)

        try:
            payload = json.loads(result.text)
            raw_answers = payload.get("answers") if isinstance(payload, dict) else None
            if not isinstance(raw_answers, list):
                raise ValueError("missing 'answers' array in JSON response")
        except Exception as exc:
            await quota.record_failure(now)
            delay = retry_delay(1, self.settings.worker_retry_base_s)
            for job, _ in to_generate:
                await self._requeue(job, f"malformed batch JSON: {exc}", delay, now)
            return Outcome("retry", delay_s=delay, error=str(exc), sent=True)

        by_key = {}
        for item in raw_answers:
            if isinstance(item, dict):
                k = str(item.get("question_key") or "").strip()
                ans = str(item.get("answer") or "").strip()
                if k and ans:
                    by_key[k] = ans

        saved = 0
        n_total = max(1, len(by_key))
        per_prompt_tok = result.usage.prompt_tokens // n_total
        per_cand_tok = result.usage.candidate_tokens // n_total
        per_thoughts_tok = result.usage.thoughts_tokens // n_total
        per_total_tok = result.usage.total_tokens // n_total
        per_duration = round(duration_ms / n_total, 1)

        for job, question in to_generate:
            key = job["question_key"]
            answer_text = by_key.get(key)
            if not answer_text:
                delay = retry_delay(job.get("attempts", 1), self.settings.worker_retry_base_s)
                await self._requeue(job, "missing from batch JSON output", delay, now)
                continue
            item_result = GenerationResult(
                text=answer_text,
                model=result.model,
                finish_reason=result.finish_reason,
                usage=Usage(
                    prompt_tokens=per_prompt_tok,
                    candidate_tokens=per_cand_tok,
                    thoughts_tokens=per_thoughts_tok,
                    total_tokens=per_total_tok,
                ),
            )
            await self._save_answer(
                job, question, item_result, template.version, per_duration, finished_at
            )
            await self._mark_done(job, finished_at)
            saved += 1

        if saved > 0:
            await quota.record_success(now, result.usage)
            logger.info(
                "Answered %s batch (%d/%d questions) in %sms (%s)",
                limits.category,
                saved,
                len(to_generate),
                duration_ms,
                limits.model,
            )
            return Outcome("success", sent=True)

        await quota.record_failure(now)
        return Outcome("retry", delay_s=self.settings.worker_retry_base_s, sent=True)

    async def recover_expired_leases(self, now: datetime) -> int:
        """Return jobs whose worker died to the queue (or fail them at max attempts)."""
        recovered = await self.db.recover_expired_leases(now, self.settings.worker_max_attempts)
        if recovered:
            logger.warning("Recovered %s expired job lease(s)", recovered)
        return recovered
