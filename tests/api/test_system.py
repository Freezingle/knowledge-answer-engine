from tests.conftest import TEST_ADMIN_KEY


async def test_health_is_ok_and_needs_no_auth(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


async def test_ready_ok_when_database_answers(client):
    r = await client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


async def test_ready_returns_503_when_database_is_down(client, fake_db):
    fake_db.healthy = False
    r = await client.get("/ready")
    assert r.status_code == 503


async def test_health_stays_ok_when_database_is_down(client, fake_db):
    fake_db.healthy = False
    assert (await client.get("/health")).status_code == 200


async def test_admin_ping_rejects_missing_key(client):
    r = await client.get("/api/v1/admin/ping")
    assert r.status_code == 401


async def test_admin_ping_rejects_wrong_key(client):
    r = await client.get("/api/v1/admin/ping", headers={"X-Admin-Key": "wrong-key"})
    assert r.status_code == 401


async def test_admin_ping_accepts_correct_key(client):
    r = await client.get("/api/v1/admin/ping", headers={"X-Admin-Key": TEST_ADMIN_KEY})
    assert r.status_code == 200
    assert r.json() == {"status": "authenticated"}


async def test_openapi_docs_available(client):
    assert (await client.get("/openapi.json")).status_code == 200
