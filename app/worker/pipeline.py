"""Job processing: claim a question, generate an answer, persist it.

The queue is MongoDB itself. A claim is an atomic ``find_one_and_update`` that sets a
lease, so adding more worker processes or lanes never generates the same answer twice.
Answers are upserted by ``question_key``, which makes retries after a crash idempotent.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from app.core.config import Settings
from app.db.schema import (
    ANSWERS,
    JOB_STATUS_DONE,
    JOB_STATUS_FAILED,
    JOB_STATUS_PENDING,
    JOB_STATUS_PROCESSING,
    JOBS,
    QUESTION_STATUS_ANSWERED,
    QUESTION_STATUS_FAILED,
    QUESTIONS,
)
from app.worker.gemini import (
    ConfigurationError,
    FatalGeminiError,
    GeminiClient,
    RateLimitedError,
    RetryableGeminiError,
    TimeoutGeminiError,
)
from app.worker.prompts import PromptStore
from app.worker.scheduler import CategoryLimits, DailyQuota, retry_delay

logger = logging.getLogger(__name__)

OutcomeStatus = Literal["idle", "success", "rate_limited", "config_error", "retry", "failed"]

# Claim order per direction. ``available_at`` stays ascending in both so a job that
# backed off is taken last; only ``_id`` flips, which is insertion order and therefore
# the order of the bank. Two machines with separate databases can then walk the bank
# from opposite ends and meet in the middle.
CLAIM_SORT_FORWARD: list[tuple[str, int]] = [("priority", 1), ("available_at", 1), ("_id", 1)]
CLAIM_SORT_REVERSE: list[tuple[str, int]] = [("priority", 1), ("available_at", 1), ("_id", -1)]


def claim_sort(direction: str) -> list[tuple[str, int]]:
    return CLAIM_SORT_REVERSE if direction == "reverse" else CLAIM_SORT_FORWARD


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
        return await self.db[JOBS].find_one_and_update(
            {
                "question_type": category,
                "status": JOB_STATUS_PENDING,
                "available_at": {"$lte": now},
            },
            {
                "$set": {
                    "status": JOB_STATUS_PROCESSING,
                    "lease_owner": self.worker_id,
                    "lease_expires_at": now + timedelta(seconds=self.settings.worker_job_lease_s),
                    "updated_at": now,
                },
                "$inc": {"attempts": 1},
            },
            sort=claim_sort(self.settings.worker_claim_direction),
        )

    async def process_one(
        self, limits: CategoryLimits, quota: DailyQuota, now: datetime
    ) -> Outcome:
        job = await self.claim(limits.category, now)
        if job is None:
            return Outcome("idle")

        question = await self.db[QUESTIONS].find_one({"question_key": job["question_key"]})
        if question is None:
            # No provider request was sent: refund the reserved quota unit.
            await quota.release(now)
            await self._fail_job(job, "question document not found", now)
            return Outcome("failed", error="question not found")

        # Crash recovery: the answer may have been written just before the process died.
        existing = await self.db[ANSWERS].find_one({"question_key": job["question_key"]})
        if existing is not None:
            await quota.release(now)
            await self._mark_done(job, now)
            return Outcome("success")

        try:
            template = self.prompts.load(
                limits.prompt_path_for(
                    question.get("topic", ""),
                    question.get("subject", ""),
                    question.get("section", ""),
                )
            )
        except (OSError, ValueError) as exc:
            await quota.release(now)
            await self._fail_job(job, f"prompt error: {exc}", now)
            return Outcome("failed", error=str(exc))

        prompt = template.render(
            question=question["text"],
            subject=question.get("subject", ""),
            topic=question.get("topic", ""),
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
            delay = retry_delay(
                job["attempts"], self.settings.worker_retry_base_s, exc.retry_after_s
            )
            # A quota rejection is not the question's fault: refund the attempt so a
            # long rate-limit window can never exhaust the job's retries.
            await self._requeue(job, str(exc), delay, now, refund_attempt=True)
            return Outcome("rate_limited", error=str(exc), delay_s=delay, sent=True)
        except ConfigurationError as exc:
            # Bad key/model: block the whole lane for 15 minutes instead of failing
            # every remaining question. The job keeps its attempt (refunded).
            await quota.record_failure(now)
            delay = 900.0
            await self._requeue(job, str(exc), delay, now, refund_attempt=True)
            return Outcome("config_error", delay_s=delay, error=str(exc), sent=True)
        except TimeoutGeminiError as exc:
            # The slow request may still be processed (and billed) upstream, so an
            # immediate retry would just spend another request. Park the job for a
            # long cooldown and move on to a different question.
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
        await self.db[ANSWERS].update_one(
            {"question_key": job["question_key"]},
            {
                "$set": {
                    "question_key": job["question_key"],
                    "question_id": question.get("_id"),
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
            },
            upsert=True,
        )

    async def _mark_done(self, job, now: datetime) -> None:
        await self.db[JOBS].update_one(
            {"_id": job["_id"]},
            {
                "$set": {
                    "status": JOB_STATUS_DONE,
                    "finished_at": now,
                    # Records whose quota key paid for the answer, so per-owner pacing
                    # and reporting stay correct when several keys share one queue.
                    "completed_by": self.settings.worker_quota_owner or self.worker_id,
                    "updated_at": now,
                    "lease_owner": None,
                    "lease_expires_at": None,
                }
            },
        )
        await self.db[QUESTIONS].update_one(
            {"question_key": job["question_key"]},
            {"$set": {"status": QUESTION_STATUS_ANSWERED, "updated_at": now}},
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
        update: dict = {
            "$set": {
                "status": JOB_STATUS_PENDING,
                "available_at": now + timedelta(seconds=delay_s),
                "last_error": error[:500],
                "lease_owner": None,
                "lease_expires_at": None,
                "updated_at": now,
            }
        }
        if refund_attempt:
            update["$inc"] = {"attempts": -1}
        await self.db[JOBS].update_one({"_id": job["_id"]}, update)

    async def _fail_job(self, job, error: str, now: datetime) -> None:
        logger.error(
            "Giving up on %s question %s: %s",
            job.get("question_type"),
            job.get("question_key", "")[:12],
            error,
        )
        await self.db[JOBS].update_one(
            {"_id": job["_id"]},
            {
                "$set": {
                    "status": JOB_STATUS_FAILED,
                    "last_error": error[:500],
                    "finished_at": now,
                    "updated_at": now,
                    "lease_owner": None,
                    "lease_expires_at": None,
                }
            },
        )
        await self.db[QUESTIONS].update_one(
            {"question_key": job["question_key"]},
            {"$set": {"status": QUESTION_STATUS_FAILED, "updated_at": now}},
        )

    async def recover_expired_leases(self, now: datetime) -> int:
        """Return jobs whose worker died to the queue (or fail them at max attempts)."""
        cursor = self.db[JOBS].find(
            {
                "status": JOB_STATUS_PROCESSING,
                "lease_expires_at": {"$lt": now},
            }
        )
        recovered = 0
        async for job in cursor:
            if job.get("attempts", 0) >= self.settings.worker_max_attempts:
                await self._fail_job(job, "lease expired after max attempts", now)
            else:
                await self.db[JOBS].update_one(
                    {"_id": job["_id"]},
                    {
                        "$set": {
                            "status": JOB_STATUS_PENDING,
                            "available_at": now,
                            "last_error": "lease expired",
                            "lease_owner": None,
                            "lease_expires_at": None,
                            "updated_at": now,
                        }
                    },
                )
                recovered += 1
        if recovered:
            logger.warning("Recovered %s expired job lease(s)", recovered)
        return recovered
