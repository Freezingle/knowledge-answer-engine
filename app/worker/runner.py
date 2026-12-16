"""Generation runner: one lane per question category, sharing quota accounting.

Both lanes run continuously (24/7). Each lane independently:

1. reads the queue and checks the deadline projection,
2. runs at the configured safe cap until it is reached, then waits for the next UTC day,
3. reserves a request against the persisted daily cap and spaces requests by RPM,
4. claims one job and generates its answer,
5. backs off on 429/5xx without losing the job.

Long-running jobs are supervised: an unexpected exception inside a lane is logged and
the lane backs off and continues, and if a lane task ever exits on its own it is
restarted. Nothing short of a stop signal should end the worker.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from functools import partial

from app.core.config import Settings
from app.core.logging import format_npt
from app.db.schema import QUESTION_TYPE_LONG, QUESTION_TYPE_SHORT
from app.worker.gemini import GeminiClient
from app.worker.pipeline import AnswerPipeline
from app.worker.prompts import PromptStore
from app.worker.scheduler import (
    CategoryLimits,
    DailyQuota,
    DailyQuotaExhausted,
    LaneLimiter,
    Planner,
    category_limits,
    next_hour_boundary,
    next_quota_reset,
    quota_day_key,
)

logger = logging.getLogger(__name__)

JANITOR_INTERVAL_S = 60.0
MAX_SLEEP_CHUNK_S = 900.0
LANE_ERROR_BACKOFF_S = 5.0
# Free-tier RPD is 20 per model. Spread it over four hourly batches instead of
# spending the whole day's allowance in the first few minutes.
REQUESTS_PER_HOUR = 5
LANE_RESTART_BASE_S = 5.0
LANE_RESTART_MAX_S = 300.0


async def sleep_or_stop(stop: asyncio.Event, seconds: float) -> None:
    """Sleep in chunks, waking immediately when the worker is asked to stop."""
    remaining = max(0.0, seconds)
    while remaining > 0 and not stop.is_set():
        chunk = min(remaining, MAX_SLEEP_CHUNK_S)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=chunk)
        remaining -= chunk


class GenerationRunner:
    def __init__(self, db, settings: Settings, gemini: GeminiClient, worker_id: str) -> None:
        self.db = db
        self.settings = settings
        self.gemini = gemini
        self.worker_id = worker_id
        self.prompts = PromptStore()
        self.pipeline = AnswerPipeline(db, settings, gemini, self.prompts, worker_id)
        self.planner = Planner(db, settings)

    async def run(self, stop: asyncio.Event) -> None:
        limits = category_limits(self.settings)
        # Fail fast on a broken prompt, before any job can be failed by it.
        self._validate_prompts(limits)
        await self._ensure_plan(stop)

        tasks: list[asyncio.Task] = []
        for category in (QUESTION_TYPE_SHORT, QUESTION_TYPE_LONG):
            lane = limits[category]
            quota = DailyQuota(self.db, lane, self.settings.worker_quota_owner)
            limiter = LaneLimiter(quota, lane.requests_per_minute)
            for index in range(lane.concurrency):
                name = f"lane-{category}-{index}"
                tasks.append(
                    asyncio.create_task(
                        self._supervise(
                            name,
                            partial(self._lane, stop, lane, quota, limiter),
                            stop,
                        ),
                        name=name,
                    )
                )
        tasks.append(
            asyncio.create_task(
                self._supervise("lease-janitor", partial(self._janitor, stop), stop),
                name="lease-janitor",
            )
        )

        logger.info(
            "Generation runner started (short=%s, long=%s, deadline=%s days)",
            self.settings.gemini_model_short,
            self.settings.gemini_model_long,
            self.settings.answer_deadline_days,
        )
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.info("Generation runner stopped")

    async def _ensure_plan(self, stop: asyncio.Event) -> None:
        """Create the deadline plan, surviving a temporary database outage."""
        delay = 5.0
        while not stop.is_set():
            try:
                await self.planner.ensure_plan(datetime.now(UTC))
                return
            except Exception:
                logger.exception("Could not create the generation plan; retrying in %.0fs", delay)
                await sleep_or_stop(stop, delay)
                delay = min(delay * 2, 60.0)

    def _validate_prompts(self, limits: dict[str, CategoryLimits]) -> None:
        for lane in limits.values():
            paths = {lane.prompt_path} | {path for _, path in lane.topic_prompts}
            for path in paths:
                try:
                    self.prompts.load(path)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"Cannot start {lane.category} lane: prompt file "
                        f"{path!r} is unusable ({exc})"
                    ) from exc

    async def _supervise(
        self,
        name: str,
        factory: Callable[[], Awaitable[None]],
        stop: asyncio.Event,
        *,
        base_delay: float = LANE_RESTART_BASE_S,
    ) -> None:
        """Keep a long-running task alive until asked to stop."""
        attempt = 0
        while not stop.is_set():
            try:
                await factory()
            except asyncio.CancelledError:
                raise
            except Exception:
                attempt += 1
                delay = min(base_delay * (2 ** (attempt - 1)), LANE_RESTART_MAX_S)
                logger.exception(
                    "%s crashed (attempt %d); restarting in %.0fs", name, attempt, delay
                )
            else:
                if stop.is_set():
                    return
                attempt = 0
                delay = base_delay
                logger.error("%s exited unexpectedly; restarting in %.0fs", name, delay)
            await sleep_or_stop(stop, delay)

    async def _lane(
        self, stop: asyncio.Event, limits: CategoryLimits, quota: DailyQuota, limiter: LaneLimiter
    ) -> None:
        at_risk_logged = False
        quota_logged_for_day: str | None = None
        hour_key: str | None = None
        calls_this_hour = 0
        rate_limit_streak = 0

        while not stop.is_set():
            try:
                now = datetime.now(UTC)
                if now.strftime("%Y-%m-%dT%H") != hour_key:
                    hour_key = now.strftime("%Y-%m-%dT%H")
                    calls_this_hour = 0
                plan = await self.planner.plan(limits, now)

                if plan.remaining == 0:
                    logger.debug("%s lane idle: no queued questions", limits.category)
                    await sleep_or_stop(stop, self.settings.worker_poll_interval_s)
                    continue

                if plan.at_risk and not at_risk_logged:
                    logger.error(
                        "%s deadline at risk: %s questions remain, %s days left, "
                        "earliest finish ~%s days. Raise %s_REQUESTS_PER_DAY or "
                        "increase ANSWER_DEADLINE_DAYS.",
                        limits.category,
                        plan.remaining,
                        plan.days_left,
                        plan.projected_days,
                        limits.category.upper(),
                    )
                    at_risk_logged = True

                if not plan.should_work:
                    # Today's cap is reached. Sleep until the provider's quota reset
                    # (midnight Pacific) so a restart cannot overshoot the daily quota.
                    reset_at = next_quota_reset(now)
                    seconds = (reset_at - now).total_seconds() + 5
                    logger.info(
                        "%s lane: daily cap reached (%s/%s). Sleeping until the quota "
                        "reset at %s (remaining %s, %s days left).",
                        limits.category,
                        plan.done_today,
                        plan.target_today,
                        format_npt(reset_at),
                        plan.remaining,
                        plan.days_left,
                    )
                    await sleep_or_stop(stop, seconds)
                    continue

                day = quota_day_key(now)
                try:
                    await limiter.acquire(now)
                    quota_logged_for_day = None
                except DailyQuotaExhausted:
                    reset_at = next_quota_reset(now)
                    if quota_logged_for_day != day:
                        logger.warning(
                            "%s lane: provider daily cap (%s) reached; resuming after "
                            "the quota reset at %s.",
                            limits.category,
                            limits.requests_per_day,
                            format_npt(reset_at),
                        )
                        quota_logged_for_day = day
                    seconds = (reset_at - now).total_seconds() + 5
                    await sleep_or_stop(stop, seconds)
                    continue

                if limits.batch_size > 1:
                    outcome = await self.pipeline.process_batch(
                        limits, quota, datetime.now(UTC), batch_size=limits.batch_size
                    )
                else:
                    outcome = await self.pipeline.process_one(limits, quota, datetime.now(UTC))

                if outcome.status == "idle":
                    await quota.release(datetime.now(UTC))
                    await sleep_or_stop(stop, self.settings.worker_poll_interval_s)
                elif outcome.status == "success":
                    rate_limit_streak = 0
                elif outcome.status == "rate_limited":
                    rate_limit_streak += 1
                    pause_s = min(
                        self.settings.worker_rate_limit_max_s,
                        outcome.delay_s * (2 ** min(3, rate_limit_streak - 1)),
                    )
                    logger.warning(
                        "%s lane hit provider quota/rate limit (streak=%d); pausing %.1f min "
                        "until next probe (jobs preserved, no attempts lost).",
                        limits.category,
                        rate_limit_streak,
                        pause_s / 60.0,
                    )
                    limiter.pause(pause_s)
                    await sleep_or_stop(stop, pause_s)
                elif outcome.status == "config_error":
                    logger.critical(
                        "%s lane blocked by a Gemini configuration error; pausing "
                        "%.0fs. Fix GEMINI_API_KEY/GEMINI_MODEL_* and the lane resumes: %s",
                        limits.category,
                        outcome.delay_s,
                        outcome.error,
                    )
                    limiter.pause(outcome.delay_s)
                elif outcome.status in {"retry", "failed"}:
                    logger.debug("%s lane outcome: %s", limits.category, outcome.status)

                if outcome.sent and outcome.status != "rate_limited":
                    calls_this_hour += 1
                    hourly_cap = self.settings.worker_requests_per_hour
                    if hourly_cap > 0 and calls_this_hour >= hourly_cap:
                        boundary = next_hour_boundary(datetime.now(UTC))
                        seconds = max(0.0, (boundary - datetime.now(UTC)).total_seconds())
                        logger.info(
                            "%s lane: sent %s requests this hour; sleeping %.0f min until %s.",
                            limits.category,
                            calls_this_hour,
                            seconds / 60,
                            format_npt(boundary),
                        )
                        await sleep_or_stop(stop, seconds)
                        hour_key = None
                        calls_this_hour = 0
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "%s lane cycle failed; retrying in %.0fs.",
                    limits.category,
                    LANE_ERROR_BACKOFF_S,
                )
                await sleep_or_stop(stop, LANE_ERROR_BACKOFF_S)

    async def _janitor(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.pipeline.recover_expired_leases(datetime.now(UTC))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Lease recovery failed; will retry.")
            await sleep_or_stop(stop, JANITOR_INTERVAL_S)
