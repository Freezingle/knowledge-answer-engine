import asyncio

from app.worker.main import WORKERS_COLLECTION, Worker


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
