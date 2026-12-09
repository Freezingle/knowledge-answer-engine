import asyncio
from datetime import UTC, datetime

from app.db.schema import JOBS
from app.worker.main import WORKERS_COLLECTION, Worker
from app.worker.pipeline import AnswerPipeline, claim_sort


async def test_beat_upserts_liveness_record(settings, fake_db):
    worker = Worker(fake_db, settings)
    await worker.beat()

    [(flt, update, upsert)] = fake_db[WORKERS_COLLECTION].updates
    assert flt == {"_id": worker.worker_id}
    assert upsert is True
    assert "last_seen_at" in update["$set"]
    assert "started_at" in update["$setOnInsert"]


async def test_beat_swallows_database_errors(settings, fake_db):
    fake_db[WORKERS_COLLECTION].fail = True
    await Worker(fake_db, settings).beat()  # must not raise


async def test_run_beats_repeatedly_until_stopped(settings, fake_db):
    stop = asyncio.Event()
    task = asyncio.create_task(Worker(fake_db, settings).run(stop))

    await asyncio.sleep(0.3)  # heartbeat interval is 0.05s in test settings
    stop.set()
    await asyncio.wait_for(task, timeout=2)

    assert len(fake_db[WORKERS_COLLECTION].updates) >= 2


async def test_run_exits_promptly_when_already_stopped(settings, fake_db):
    stop = asyncio.Event()
    stop.set()
    await asyncio.wait_for(Worker(fake_db, settings).run(stop), timeout=1)
    assert fake_db[WORKERS_COLLECTION].updates == []


async def test_configured_worker_id_is_used(settings, fake_db):
    settings.worker_id = "worker-fixed"
    assert Worker(fake_db, settings).worker_id == "worker-fixed"


def test_claim_sort_defaults_to_top_of_the_bank():
    assert claim_sort("forward")[-1] == ("_id", 1)
    assert claim_sort("forward") == claim_sort("anything-unknown")


async def test_reverse_direction_claims_the_bottom_of_the_bank(settings, fake_db):
    settings.worker_claim_direction = "reverse"
    pipeline = AnswerPipeline(fake_db, settings, gemini=None, prompts=None, worker_id="w1")

    await pipeline.claim("short", datetime.now(UTC))

    [(filt, _update, sort)] = fake_db[JOBS].claims
    assert filt["question_type"] == "short"
    assert sort == [("priority", 1), ("available_at", 1), ("_id", -1)]


async def test_done_jobs_record_the_quota_owner_that_paid(settings, fake_db):
    settings.worker_quota_owner = "laptop"
    pipeline = AnswerPipeline(fake_db, settings, gemini=None, prompts=None, worker_id="w1")

    await pipeline._mark_done({"_id": "job-1", "question_key": "q1"}, datetime.now(UTC))

    [(flt, update, _upsert)] = fake_db[JOBS].updates
    assert flt == {"_id": "job-1"}
    assert update["$set"]["completed_by"] == "laptop"
