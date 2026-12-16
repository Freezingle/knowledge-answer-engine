import asyncio

import pytest

from app.worker import runner as runner_module
from app.worker.pipeline import Outcome
from app.worker.runner import GenerationRunner
from app.worker.scheduler import DayPlan, category_limits


def _runner(settings) -> GenerationRunner:
    # This worker id and the unset DB/Gemini clients are fine: each test only drives
    # the supervision/lane code paths it needs.
    return GenerationRunner(None, settings, None, "test-worker")


async def test_supervise_restarts_a_crashed_lane_until_stopped(settings):
    stop = asyncio.Event()
    calls = 0

    async def factory() -> None:
        nonlocal calls
        calls += 1
        if calls >= 3:
            stop.set()
            return
        raise RuntimeError("transient failure")

    await asyncio.wait_for(
        _runner(settings)._supervise("lane-short-0", factory, stop, base_delay=0.01),
        timeout=1,
    )

    assert calls == 3


async def test_lane_continues_after_an_unexpected_error(settings, monkeypatch):
    monkeypatch.setattr(runner_module, "LANE_ERROR_BACKOFF_S", 0.01)
    settings.worker_poll_interval_s = 0.01
    stop = asyncio.Event()
    limits = category_limits(settings)["short"]

    class FlakyPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan(self, lane_limits, now):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("database went away")
            stop.set()
            return DayPlan(
                category=lane_limits.category,
                remaining=0,
                done_today=0,
                target_today=0,
                days_left=90,
                at_risk=False,
                projected_days=0,
            )

    runner = _runner(settings)
    runner.planner = FlakyPlanner()

    await asyncio.wait_for(
        runner._lane(stop, limits, quota=None, limiter=None),
        timeout=1,
    )

    assert runner.planner.calls == 2


async def test_lane_sleeps_between_hourly_request_batches(settings, monkeypatch):
    stop = asyncio.Event()
    limits = category_limits(settings)["short"]
    sleeps: list[float] = []

    class AlwaysWorkPlanner:
        async def plan(self, lane_limits, now):
            return DayPlan(
                category=lane_limits.category,
                remaining=100,
                done_today=0,
                target_today=20,
                days_left=90,
                at_risk=False,
                projected_days=5,
            )

    class AlwaysSuccessPipeline:
        def __init__(self) -> None:
            self.calls = 0

        async def process_one(self, lane_limits, quota, now):
            self.calls += 1
            if self.calls >= runner_module.REQUESTS_PER_HOUR + 1:
                stop.set()
            return Outcome("success", sent=True)

    class NoopLimiter:
        async def acquire(self, now):
            return None

    async def fake_sleep(stop_event, seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(runner_module, "sleep_or_stop", fake_sleep)
    runner = _runner(settings)
    runner.planner = AlwaysWorkPlanner()
    runner.pipeline = AlwaysSuccessPipeline()

    await asyncio.wait_for(
        runner._lane(stop, limits, quota=None, limiter=NoopLimiter()),
        timeout=1,
    )

    assert runner.pipeline.calls == runner_module.REQUESTS_PER_HOUR + 1
    assert len(sleeps) == 1
    assert 0 < sleeps[0] <= 3600


async def test_run_rejects_a_broken_prompt_before_touching_the_queue(settings, tmp_path):
    settings.short_prompt_path = str(tmp_path / "missing-short.txt")
    stop = asyncio.Event()

    with pytest.raises(RuntimeError, match="short lane"):
        await _runner(settings).run(stop)


async def test_lane_backs_off_exponentially_on_rate_limit_and_resets_on_success(
    settings, monkeypatch
):
    settings.worker_rate_limit_base_s = 100.0
    settings.worker_rate_limit_max_s = 500.0
    settings.worker_requests_per_hour = 0
    stop = asyncio.Event()
    limits = category_limits(settings)["short"]
    pauses: list[float] = []
    sleeps: list[float] = []

    class AlwaysWorkPlanner:
        async def plan(self, lane_limits, now):
            return DayPlan(
                category=lane_limits.category,
                remaining=100,
                done_today=0,
                target_today=200,
                days_left=90,
                at_risk=False,
                projected_days=1,
            )

    class RateLimitedThenSuccessPipeline:
        def __init__(self) -> None:
            self.calls = 0

        async def process_one(self, lane_limits, quota, now):
            self.calls += 1
            if self.calls <= 3:
                return Outcome("rate_limited", delay_s=100.0, sent=True)
            if self.calls == 4:
                return Outcome("success", sent=True)
            stop.set()
            return Outcome("rate_limited", delay_s=100.0, sent=True)

    class RecordingLimiter:
        async def acquire(self, now):
            return None

        def pause(self, seconds):
            pauses.append(seconds)

    async def fake_sleep(stop_event, seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(runner_module, "sleep_or_stop", fake_sleep)
    runner = _runner(settings)
    runner.planner = AlwaysWorkPlanner()
    runner.pipeline = RateLimitedThenSuccessPipeline()

    await asyncio.wait_for(
        runner._lane(stop, limits, quota=None, limiter=RecordingLimiter()),
        timeout=1,
    )

    # Streak 1 -> 100s, streak 2 -> 200s, streak 3 -> 400s, success resets streak, next -> 100s
    assert pauses == [100.0, 200.0, 400.0, 100.0]
    assert sleeps == [100.0, 200.0, 400.0, 100.0]
