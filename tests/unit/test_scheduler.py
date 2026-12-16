from datetime import UTC, datetime

import pytest

from app.worker.scheduler import (
    CategoryLimits,
    DailyQuota,
    DailyQuotaExhausted,
    compute_day_plan,
    next_hour_boundary,
    next_quota_reset,
    quota_day_key,
    retry_delay,
    start_of_quota_day,
)


def test_runs_at_full_cap_and_finishes_within_deadline():
    plan = compute_day_plan(
        category="short", remaining=3000, done_today=0, days_left=60, daily_cap=500
    )

    assert plan.target_today == 500
    assert plan.should_work is True
    assert plan.at_risk is False
    assert plan.projected_days == 6


def test_target_is_cap_even_after_some_work_today():
    plan = compute_day_plan(
        category="short", remaining=2000, done_today=50, days_left=50, daily_cap=500
    )

    assert plan.target_today == 500
    assert plan.should_work is True


def test_work_stops_for_the_day_once_cap_reached():
    plan = compute_day_plan(
        category="short", remaining=2000, done_today=500, days_left=60, daily_cap=500
    )

    assert plan.should_work is False


def test_cap_below_requirement_flags_deadline_at_risk():
    plan = compute_day_plan(
        category="long", remaining=1000, done_today=0, days_left=10, daily_cap=50
    )

    assert plan.at_risk is True
    assert plan.target_today == 50
    assert plan.projected_days == 20


def test_no_remaining_work_means_idle():
    plan = compute_day_plan(
        category="short", remaining=0, done_today=10, days_left=60, daily_cap=500
    )

    assert plan.should_work is False
    assert plan.target_today == 0


def test_quota_reset_is_midnight_pacific():
    # 23:59 UTC on 2026-12-07 is 15:59 PST; the quota resets at 00:00 PST.
    now = datetime(2026, 12, 7, 23, 59, tzinfo=UTC)

    assert next_quota_reset(now) == datetime(2026, 12, 8, 8, 0, tzinfo=UTC)


def test_quota_day_rolls_at_pacific_midnight_not_utc():
    # 00:05 UTC on Dec 8 is still 16:05 PST on Dec 7.
    just_after_utc_midnight = datetime(2026, 12, 8, 0, 5, tzinfo=UTC)

    assert quota_day_key(just_after_utc_midnight) == "2026-12-07"
    assert start_of_quota_day(just_after_utc_midnight) == datetime(2026, 12, 7, 8, 0, tzinfo=UTC)
    assert quota_day_key(datetime(2026, 12, 8, 8, 5, tzinfo=UTC)) == "2026-12-08"


def test_quota_reset_tracks_daylight_saving():
    # July is PDT (UTC-7), so midnight Pacific is 07:00 UTC.
    now = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)

    assert next_quota_reset(now) == datetime(2026, 7, 2, 7, 0, tzinfo=UTC)


def test_next_hour_boundary_is_the_top_of_the_next_hour():
    now = datetime(2026, 12, 7, 10, 34, 56, tzinfo=UTC)

    assert next_hour_boundary(now) == datetime(2026, 12, 7, 11, 0, tzinfo=UTC)


def test_retry_delay_honours_retry_after_and_caps_backoff():
    assert 5 <= retry_delay(1, 30, retry_after_s=5) <= 6
    assert 30 <= retry_delay(1, 30) <= 36
    # Backoff ceiling is one hour, plus jitter.
    assert 3600 <= retry_delay(10, 30) <= 4320


class FakeDb:
    """Mimics atomic quota reservation in PostgreSQL."""

    def __init__(self) -> None:
        self.counters: dict[str, dict] = {}

    async def reserve_quota(
        self,
        *,
        counter_id: str,
        day: str,
        category: str,
        owner: str | None,
        model: str,
        limit: int,
        now,
    ) -> bool:
        doc = self.counters.get(counter_id)
        if doc is None:
            if limit < 1:
                return False
            self.counters[counter_id] = {
                "id": counter_id,
                "day": day,
                "category": category,
                "owner": owner,
                "model": model,
                "requests": 1,
                "succeeded": 0,
                "failed": 0,
                "prompt_tokens": 0,
                "candidate_tokens": 0,
                "created_at": now,
            }
            return True
        if doc["requests"] >= limit:
            return False
        doc["requests"] += 1
        return True

    async def release_quota(self, counter_id: str) -> None:
        doc = self.counters.get(counter_id)
        if doc and doc["requests"] > 0:
            doc["requests"] -= 1

    async def record_quota_success(
        self, counter_id: str, prompt_tokens: int, candidate_tokens: int
    ) -> None:
        doc = self.counters.get(counter_id)
        if doc:
            doc["succeeded"] += 1
            doc["prompt_tokens"] += prompt_tokens
            doc["candidate_tokens"] += candidate_tokens

    async def record_quota_failure(self, counter_id: str) -> None:
        doc = self.counters.get(counter_id)
        if doc:
            doc["failed"] += 1


def _limits(per_day: int = 2) -> CategoryLimits:
    return CategoryLimits(
        category="short",
        model="gemini-test",
        requests_per_minute=60,
        requests_per_day=per_day,
        concurrency=1,
        max_output_tokens=512,
        thinking_level="minimal",
        prompt_path="p",
    )


async def test_daily_quota_enforces_cap_and_resets_next_pacific_day():
    quota = DailyQuota(FakeDb(), _limits(per_day=2))
    now = datetime(2026, 12, 7, 10, tzinfo=UTC)

    await quota.reserve(now)
    await quota.reserve(now)
    with pytest.raises(DailyQuotaExhausted):
        await quota.reserve(now)

    # 00:05 UTC is still the same Pacific day, so the cap still applies.
    with pytest.raises(DailyQuotaExhausted):
        await quota.reserve(datetime(2026, 12, 8, 0, 5, tzinfo=UTC))

    # After midnight Pacific (08:00 UTC in winter) a fresh counter starts.
    await quota.reserve(datetime(2026, 12, 8, 8, 5, tzinfo=UTC))


async def test_each_quota_owner_gets_its_own_daily_allowance():
    db = FakeDb()
    now = datetime(2026, 12, 7, 10, tzinfo=UTC)
    mine = DailyQuota(db, _limits(per_day=1), owner="laptop")
    friends = DailyQuota(db, _limits(per_day=1), owner="friend")

    await mine.reserve(now)
    with pytest.raises(DailyQuotaExhausted):
        await mine.reserve(now)
    await friends.reserve(now)  # a different key has its own budget

    assert set(db.counters) == {"laptop:short:2026-12-07", "friend:short:2026-12-07"}
    assert next(iter(db.counters.values()))["owner"] == "laptop"


async def test_releasing_an_unused_reservation_refunds_the_request():
    db = FakeDb()
    quota = DailyQuota(db, _limits(per_day=1))
    now = datetime(2026, 12, 7, 10, tzinfo=UTC)

    await quota.reserve(now)
    await quota.release(now)
    await quota.reserve(now)  # would raise if the refund did not happen

    assert next(iter(db.counters.values()))["requests"] == 1


def test_category_limits_has_one_lane_per_question_type(settings):
    from app.db.schema import QUESTION_TYPES
    from app.worker.scheduler import category_limits

    limits = category_limits(settings)

    assert set(limits) == set(QUESTION_TYPES) == {"short", "long"}
    assert isinstance(limits["short"], CategoryLimits)
    assert limits["short"].model == settings.gemini_model_short
    assert limits["long"].model == settings.gemini_model_long
    assert limits["short"].prompt_path == settings.short_prompt_path
    assert limits["long"].prompt_path == settings.long_prompt_path


def test_section_d_prompt_is_chosen_by_topic_not_type(settings):
    from app.worker.scheduler import category_limits

    lane = category_limits(settings)["long"]

    assert (
        lane.prompt_path_for(
            "Technical Proposal-Based Questions", "Technical Writing", "D"
        )
        == settings.technical_proposal_prompt_path
    )
    assert (
        lane.prompt_path_for("Essay-Based Questions", "Technical Writing", "D")
        == settings.technical_essay_prompt_path
    )
    assert (
        lane.prompt_path_for("Views and Criticism-Based Question", "Technical Writing", "D")
        == settings.technical_views_prompt_path
    )
    # Case-study topics are domains, so the subject picks their prompt.
    assert (
        lane.prompt_path_for("Healthcare Information Systems", "Case Study", "D")
        == settings.case_study_prompt_path
    )
    # A bare "view" keyword must not capture Section C topics like this one.
    assert (
        lane.prompt_path_for("3D Geometry and Viewing", "Computer Graphics", "D")
        == settings.long_prompt_path
    )
    assert lane.prompt_path_for("Something else", "Computer Networks", "D") == (
        settings.long_prompt_path
    )


def test_section_d_keywords_only_apply_to_section_d(settings):
    from app.worker.scheduler import category_limits

    lane = category_limits(settings)["long"]

    # Same topic/subject text as a Section D style, but from another section: the lane
    # default is used, because the section gate runs before any keyword matching.
    for section in ("A", "B", "C", ""):
        assert lane.prompt_path_for("Essay-Based Questions", "Technical Writing", section) == (
            settings.long_prompt_path
        )
        assert (
            lane.prompt_path_for("Healthcare Information Systems", "Case Study", section)
            == settings.long_prompt_path
        )
    # Section is optional for callers that only ever handle Section D, but omitting it
    # is the safe default: no keywords are matched.
    assert lane.prompt_path_for("Essay-Based Questions", "Technical Writing") == (
        settings.long_prompt_path
    )
