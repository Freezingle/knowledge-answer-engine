"""Shared fixtures. No test here talks to a real AI provider or a real MongoDB."""

import os

import httpx
import pytest

from app.core.config import Settings, get_settings
from app.main import create_app

TEST_ADMIN_KEY = "test-admin-key-0123456789"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        mongodb_uri="mongodb://localhost:27017",
        admin_api_key=TEST_ADMIN_KEY,
        worker_heartbeat_interval_s=0.05,
    )


class FakeDatabase:
    """Stands in for AsyncDatabase: answers ``command`` and records collection writes."""

    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.collections: dict[str, FakeCollection] = {}

    async def command(self, name: str) -> dict:
        if not self.healthy:
            raise ConnectionError("mongo down")
        return {"ok": 1}

    def __getitem__(self, name: str) -> "FakeCollection":
        return self.collections.setdefault(name, FakeCollection())


class FakeCollection:
    def __init__(self) -> None:
        self.updates: list[tuple[dict, dict, bool]] = []
        self.claims: list[tuple[dict, dict, list | None]] = []
        self.fail = False

    async def update_one(self, flt: dict, update: dict, upsert: bool = False) -> None:
        if self.fail:
            raise ConnectionError("mongo down")
        self.updates.append((flt, update, upsert))

    async def find_one_and_update(
        self, flt: dict, update: dict, sort: list | None = None, **kwargs
    ):
        """Records the claim and returns no job, so tests only inspect the query."""
        if self.fail:
            raise ConnectionError("mongo down")
        self.claims.append((flt, update, sort))
        return None


@pytest.fixture
def fake_db() -> FakeDatabase:
    return FakeDatabase()


@pytest.fixture
async def client(settings: Settings, fake_db: FakeDatabase):
    """HTTP client wired to the app with fake settings and a fake database."""
    from app.api.dependencies import get_db

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = lambda: fake_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.fixture
def mongodb_uri_test() -> str:
    """Real MongoDB for integration tests; skipped unless MONGODB_URI_TEST is set."""
    uri = os.environ.get("MONGODB_URI_TEST")
    if not uri:
        pytest.skip("MONGODB_URI_TEST not set")
    return uri
