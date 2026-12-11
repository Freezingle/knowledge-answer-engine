"""Per-category quota and deadline pacing.

Two guarantees:

1. **No quota surprises.** Each category (short/long) has its own RPM spacing and a
   daily request cap persisted in MongoDB under ``generation_counters``. The worker
   reserves a request before calling Gemini, so restarts and multiple worker processes
   cannot exceed the provider's daily limit for that model.
2. **Finish within the deadline.** ``ANSWER_DEADLINE_DAYS`` is stored once, when the
   plan is created. Each lane works continuously at its configured safe cap (never
   above the provider quota), which finishes as early as the quota allows. Every cycle
   also projects the finish date; if the cap cannot clear the bank within the deadline,
   the plan is flagged ``at_risk`` and the worker logs a clear warning instead of
   silently missing the date.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as day_time
from zoneinfo import ZoneInfo

from pymongo.errors import DuplicateKeyError

from app.core.config import Settings
from app.db.schema import (
    GENERATION_COUNTERS,
    JOB_STATUS_DONE,
    JOB_STATUS_PENDING,
    JOB_STATUS_PROCESSING,
    JOBS,
    PIPELINE_STATE,
    PLAN_DOC_ID,
    QUESTION_TYPE_LONG,
    QUESTION_TYPE_SHORT,
    SECTION_D,
)
from app.worker.gemini import Usage

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 86400.0
# Gemini's free-tier daily request quotas reset at midnight Pacific time, not UTC.
QUOTA_TIMEZONE = ZoneInfo("America/Los_Angeles")


@dataclass(frozen=True)
class CategoryLimits:
    category: str
    model: str
    requests_per_minute: int
    requests_per_day: int
    concurrency: int
    max_output_tokens: int
    thinking_level: str
    prompt_path: str
    # Section D has one prompt per style. Pairs are (keyword, prompt path), checked in
    # order against "<topic> <subject>", so a technical-writing style matches on topic
    # and a case study (whose topics are domains) matches on its subject. Only Section D
    # questions are eligible, so a keyword can never capture a question from another
    # section.
    topic_prompts: tuple[tuple[str, str], ...] = ()

    def prompt_path_for(
        self, topic: str = "", subject: str = "", section: str = ""
    ) -> str:
        """The prompt for a Section D question's style, else the lane default."""
        if not self.topic_prompts or section != SECTION_D:
            return self.prompt_path
        needle = f"{topic or ''} {subject or ''}".casefold()
        for keyword, path in self.topic_prompts:
            if keyword.casefold() in needle:
                return path
        return self.prompt_path


@dataclass(frozen=True)
class DayPlan:
    category: str
    remaining: int
    done_today: int
    target_today: int
    days_left: int
    at_risk: bool
    projected_days: int

    @property
    def should_work(self) -> bool:
        return self.remaining > 0 and self.done_today < self.target_today


def category_limits(settings: Settings) -> dict[str, CategoryLimits]:
    return {
        QUESTION_TYPE_SHORT: CategoryLimits(
            category=QUESTION_TYPE_SHORT,
            model=settings.gemini_model_short,
            requests_per_minute=settings.short_requests_per_minute,
            requests_per_day=settings.short_requests_per_day,
            concurrency=settings.short_concurrency,
            max_output_tokens=settings.gemini_short_max_output_tokens,
            thinking_level=settings.gemini_short_thinking_level,
            prompt_path=settings.short_prompt_path,
        ),
        QUESTION_TYPE_LONG: CategoryLimits(
            category=QUESTION_TYPE_LONG,
            model=settings.gemini_model_long,
            requests_per_minute=settings.long_requests_per_minute,
            requests_per_day=settings.long_requests_per_day,
            concurrency=settings.long_concurrency,
            max_output_tokens=settings.gemini_long_max_output_tokens,
            thinking_level=settings.gemini_long_thinking_level,
            prompt_path=settings.long_prompt_path,
            # Keywords stay specific: a bare "view" would also match Section C topics
            # such as "3D Geometry and Viewing".
            topic_prompts=(
                ("technical proposal", settings.technical_proposal_prompt_path),
                ("essay", settings.technical_essay_prompt_path),
                ("views and criticism", settings.technical_views_prompt_path),
                ("case study", settings.case_study_prompt_path),
            ),
        ),
    }


def compute_day_plan(
    *, category: str, remaining: int, done_today: int, days_left: int, daily_cap: int
) -> DayPlan:
    """Pure pacing calculation (easy to test without a database).

    The lane runs at the full safe cap (that is the fastest the provider quota allows),
    and the deadline is used as a feasibility check rather than a throttle.
    """
    days = max(1, days_left)
    cap = max(1, daily_cap)
    projected = 0 if remaining == 0 else max(1, -(-remaining // cap))
    return DayPlan(
        category=category,
        remaining=remaining,
        done_today=done_today,
        target_today=cap if remaining else 0,
        days_left=days,
        at_risk=remaining > 0 and projected > days,
        projected_days=projected,
    )


def retry_delay(attempts: int, base_s: float, retry_after_s: float | None = None) -> float:
    """Exponential backoff with jitter, honouring the provider's Retry-After."""
    if retry_after_s is not None:
        ceiling = max(0.0, retry_after_s)
    else:
        ceiling = min(base_s * (2 ** max(0, attempts - 1)), 3600.0)
    return round(ceiling * random.uniform(1.0, 1.2), 3)


def quota_day_key(now: datetime) -> str:
    """The Gemini quota day (Pacific date) containing ``now``."""
    return now.astimezone(QUOTA_TIMEZONE).strftime("%Y-%m-%d")


def next_quota_reset(now: datetime) -> datetime:
    """The next midnight Pacific time, as a UTC instant."""
    local = now.astimezone(QUOTA_TIMEZONE)
    tomorrow = local.date() + timedelta(days=1)
    reset_local = datetime.combine(tomorrow, day_time.min, tzinfo=QUOTA_TIMEZONE)
    return reset_local.astimezone(UTC)


def start_of_quota_day(now: datetime) -> datetime:
    """The start of the Pacific quota day containing ``now``, as a UTC instant."""
    local = now.astimezone(QUOTA_TIMEZONE)
    start_local = datetime.combine(local.date(), day_time.min, tzinfo=QUOTA_TIMEZONE)
    return start_local.astimezone(UTC)


def next_hour_boundary(now: datetime) -> datetime:
    """The top of the next hour, used to space requests into hourly batches."""
    return (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)


def days_remaining(deadline: datetime, now: datetime) -> int:
    """Whole days until the deadline, never negative."""
    seconds = (deadline - now).total_seconds()
    return max(0, -(-int(seconds) // int(SECONDS_PER_DAY)))


class DailyQuotaExhausted(Exception):
    def __init__(self, category: str) -> None:
        super().__init__(f"Daily request quota exhausted for {category}")
        self.category = category


class DailyQuota:
    """Persisted per-day request budget for one category/model.

    The budget belongs to an ``owner`` when one is configured, because the provider's
    quota is per API key/project: two machines on different keys must not share one
    counter, or the second key's allowance goes unspent. With no owner the counter is
    shared per category, which is right for a single key.
    """

    def __init__(self, db, limits: CategoryLimits, owner: str | None = None) -> None:
        self.db = db
        self.limits = limits
        self.owner = owner

    @staticmethod
    def _day_key(now: datetime) -> str:
        return quota_day_key(now)

    def _id(self, now: datetime) -> str:
        key = f"{self.limits.category}:{self._day_key(now)}"
        return f"{self.owner}:{key}" if self.owner else key

    async def reserve(self, now: datetime) -> None:
        """Atomically reserve one request; raise if today's cap is reached."""
        limit = self.limits.requests_per_day
        try:
            document = await self.db[GENERATION_COUNTERS].find_one_and_update(
                {"_id": self._id(now), "requests": {"$lt": limit}},
                {
                    "$inc": {"requests": 1},
                    "$setOnInsert": {
                        "day": self._day_key(now),
                        "category": self.limits.category,
                        "owner": self.owner,
                        "model": self.limits.model,
                        "succeeded": 0,
                        "failed": 0,
                        "prompt_tokens": 0,
                        "candidate_tokens": 0,
                        "created_at": now,
                    },
                },
                upsert=True,
                return_document=True,
            )
        except DuplicateKeyError as exc:
            # Document exists at the cap; the upsert could not insert it again.
            raise DailyQuotaExhausted(self.limits.category) from exc
        if document is None:
            raise DailyQuotaExhausted(self.limits.category)

    async def release(self, now: datetime) -> None:
        """Refund a reserved request that was never sent (idle claim or cached answer)."""
        await self.db[GENERATION_COUNTERS].update_one(
            {"_id": self._id(now), "requests": {"$gt": 0}},
            {"$inc": {"requests": -1}},
        )

    async def record_success(self, now: datetime, usage: Usage) -> None:
        await self.db[GENERATION_COUNTERS].update_one(
            {"_id": self._id(now)},
            {
                "$inc": {
                    "succeeded": 1,
                    "prompt_tokens": usage.prompt_tokens,
                    "candidate_tokens": usage.candidate_tokens,
                }
            },
        )

    async def record_failure(self, now: datetime) -> None:
        await self.db[GENERATION_COUNTERS].update_one(
            {"_id": self._id(now)}, {"$inc": {"failed": 1}}
        )


class LaneLimiter:
    """Combines RPM spacing with the persisted daily quota for one category."""

    def __init__(self, quota: DailyQuota, requests_per_minute: int) -> None:
        self.quota = quota
        self._min_interval = 60.0 / max(1, requests_per_minute)
        self._next_allowed = 0.0
        self._lock = asyncio.Lock()

    def pause(self, seconds: float) -> None:
        """Provider asked us to slow down; applies to every task in the lane."""
        self._next_allowed = max(self._next_allowed, time.monotonic() + max(0.0, seconds))

    async def acquire(self, now: datetime) -> None:
        async with self._lock:
            wait = self._next_allowed - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            await self.quota.reserve(now)
            self._next_allowed = time.monotonic() + self._min_interval


class Planner:
    """Reads queue counts and turns them into a daily target per category."""

    def __init__(self, db, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    async def ensure_plan(self, now: datetime) -> None:
        """Create the plan once, and let a changed deadline apply from the start date.

        The start date is never reset on restart, so changing ANSWER_DEADLINE_DAYS
        adjusts the deadline without giving the bank a fresh full window.
        """
        existing = await self.db[PIPELINE_STATE].find_one({"_id": PLAN_DOC_ID})
        started_at = existing.get("started_at", now) if existing else now
        deadline = started_at + timedelta(days=self.settings.answer_deadline_days)
        await self.db[PIPELINE_STATE].update_one(
            {"_id": PLAN_DOC_ID},
            {
                "$set": {
                    "deadline_at": deadline,
                    "deadline_days": self.settings.answer_deadline_days,
                },
                "$setOnInsert": {"started_at": started_at, "created_at": now},
            },
            upsert=True,
        )

    async def deadline(self) -> datetime | None:
        document = await self.db[PIPELINE_STATE].find_one({"_id": PLAN_DOC_ID})
        if not document:
            return None
        return document.get("deadline_at")

    @staticmethod
    def _days_left(deadline: datetime, now: datetime) -> int:
        # Keep at least one day so the target calculation never divides by zero.
        return max(1, days_remaining(deadline, now))

    async def plan(self, limits: CategoryLimits, now: datetime) -> DayPlan:
        deadline = await self.deadline() or (
            now + timedelta(days=self.settings.answer_deadline_days)
        )
        types = [JOB_STATUS_PENDING, JOB_STATUS_PROCESSING]
        remaining = await self.db[JOBS].count_documents(
            {"question_type": limits.category, "status": {"$in": types}}
        )
        done_today_query: dict = {
            "question_type": limits.category,
            "status": JOB_STATUS_DONE,
            "finished_at": {"$gte": start_of_quota_day(now)},
        }
        # With a quota owner, this lane is paced against its own day's work; otherwise
        # every worker's answers count towards one shared daily target.
        if self.settings.worker_quota_owner:
            done_today_query["completed_by"] = self.settings.worker_quota_owner
        done_today = await self.db[JOBS].count_documents(done_today_query)
        return compute_day_plan(
            category=limits.category,
            remaining=remaining,
            done_today=done_today,
            days_left=self._days_left(deadline, now),
            daily_cap=limits.requests_per_day,
        )
