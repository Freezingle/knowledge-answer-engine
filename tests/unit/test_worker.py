import asyncio
from datetime import UTC, datetime

from app.worker.main import Worker
from app.worker.pipeline import AnswerPipeline, claim_direction


async def test_beat_upserts_liveness_record(settings, fake_db):
    worker = Worker(fake_db, settings)
    await worker.beat()

    [beat] = fake_db.worker_beats
    assert beat["id"] == worker.worker_id
    assert beat["last_seen_at"] >= beat["started_at"]


async def test_beat_swallows_database_errors(settings, fake_db):
    fake_db.fail = True
    await Worker(fake_db, settings).beat()  # must not raise


async def test_run_beats_repeatedly_until_stopped(settings, fake_db):
    stop = asyncio.Event()
    task = asyncio.create_task(Worker(fake_db, settings).run(stop))

    await asyncio.sleep(0.3)  # heartbeat interval is 0.05s in test settings
    stop.set()
    await asyncio.wait_for(task, timeout=2)

    assert len(fake_db.worker_beats) >= 2


async def test_run_exits_promptly_when_already_stopped(settings, fake_db):
    stop = asyncio.Event()
    stop.set()
    await asyncio.wait_for(Worker(fake_db, settings).run(stop), timeout=1)
    assert fake_db.worker_beats == []


async def test_configured_worker_id_is_used(settings, fake_db):
    settings.worker_id = "worker-fixed"
    assert Worker(fake_db, settings).worker_id == "worker-fixed"


def test_claim_direction_defaults_to_forward():
    assert claim_direction("forward") == "forward"
    assert claim_direction("anything-unknown") == "forward"
    assert claim_direction("reverse") == "reverse"


async def test_reverse_direction_claims_the_bottom_of_the_bank(settings, fake_db):
    settings.worker_claim_direction = "reverse"
    pipeline = AnswerPipeline(fake_db, settings, gemini=None, prompts=None, worker_id="w1")

    await pipeline.claim("short", datetime.now(UTC))

    [claim] = fake_db.claims
    assert claim["category"] == "short"
    assert claim["direction"] == "reverse"


async def test_done_jobs_record_the_quota_owner_that_paid(settings, fake_db):
    settings.worker_quota_owner = "laptop"
    pipeline = AnswerPipeline(fake_db, settings, gemini=None, prompts=None, worker_id="w1")

    await pipeline._mark_done({"id": 1, "question_key": "q1"}, datetime.now(UTC))

    [done] = fake_db.done_updates
    assert done["job_id"] == 1
    assert done["completed_by"] == "laptop"
