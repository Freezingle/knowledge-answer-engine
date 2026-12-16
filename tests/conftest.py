"""Shared fixtures. No test here talks to a real AI provider or a real PostgreSQL DB."""

import os
from datetime import datetime
from typing import Any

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
        database_url="postgresql://user:pass@localhost:5432/loksewa_test",
        admin_api_key=TEST_ADMIN_KEY,
        worker_heartbeat_interval_s=0.05,
    )


class FakeDatabase:
    """In-memory stand-in for ``app.db.postgres.Database``."""

    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.fail = False
        self.worker_beats: list[dict[str, Any]] = []
        self.claims: list[dict[str, Any]] = []
        self.done_updates: list[dict[str, Any]] = []
        self.questions: list[dict[str, Any]] = []
        self.jobs: list[dict[str, Any]] = []
        self.answers: list[dict[str, Any]] = []
        self.counters: dict[str, dict[str, Any]] = {}
        self.plan: dict[str, Any] | None = None

    async def open(self, *, wait: bool = False) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping(self) -> bool:
        return self.healthy

    async def beat_worker(
        self, worker_id: str, host: str, started_at: datetime, last_seen_at: datetime
    ) -> None:
        if self.fail:
            raise ConnectionError("postgres down")
        self.worker_beats.append(
            {
                "id": worker_id,
                "host": host,
                "started_at": started_at,
                "last_seen_at": last_seen_at,
            }
        )

    async def claim_job(
        self,
        category: str,
        worker_id: str,
        lease_expires_at: datetime,
        now: datetime,
        direction: str = "forward",
    ) -> dict[str, Any] | None:
        if self.fail:
            raise ConnectionError("postgres down")
        self.claims.append(
            {
                "category": category,
                "worker_id": worker_id,
                "lease_expires_at": lease_expires_at,
                "now": now,
                "direction": direction,
            }
        )
        return None

    async def mark_job_done(
        self, job_id: Any, question_key: str, completed_by: str, now: datetime
    ) -> None:
        self.done_updates.append(
            {
                "job_id": job_id,
                "question_key": question_key,
                "completed_by": completed_by,
                "now": now,
            }
        )

    async def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        return self.plan

    async def get_progress_snapshot(self, day: str) -> dict[str, Any]:
        q_counts: dict[tuple[str, str], int] = {}
        for q in self.questions:
            k = (q["question_type"], q["status"])
            q_counts[k] = q_counts.get(k, 0) + 1

        j_counts: dict[tuple[str, str], int] = {}
        for j in self.jobs:
            k = (j["question_type"], j["status"])
            j_counts[k] = j_counts.get(k, 0) + 1

        counters_by_cat: dict[str, dict[str, Any]] = {}
        for c in self.counters.values():
            if c.get("day") != day:
                continue
            cat = c["category"]
            agg = counters_by_cat.setdefault(
                cat,
                {
                    "category": cat,
                    "requests": 0,
                    "succeeded": 0,
                    "failed": 0,
                    "prompt_tokens": 0,
                    "candidate_tokens": 0,
                },
            )
            for field in ("requests", "succeeded", "failed", "prompt_tokens", "candidate_tokens"):
                agg[field] += int(c.get(field, 0))

        return {
            "questions": [
                {"question_type": qt, "status": st, "n": n} for (qt, st), n in q_counts.items()
            ],
            "jobs": [
                {"question_type": qt, "status": st, "n": n} for (qt, st), n in j_counts.items()
            ],
            "counters": counters_by_cat,
            "answers_stored": len(self.answers),
        }

    async def get_failed_jobs(self, limit: int) -> list[dict[str, Any]]:
        by_key = {q["question_key"]: q for q in self.questions}
        failed = [j for j in self.jobs if j.get("status") == "failed"]
        failed.sort(key=lambda j: j.get("finished_at") or datetime.min, reverse=True)
        out = []
        for j in failed[:limit]:
            q = by_key.get(j["question_key"], {})
            out.append(
                {
                    "question_key": j["question_key"],
                    "question_type": j.get("question_type"),
                    "subject": q.get("subject"),
                    "topic": q.get("topic"),
                    "number": q.get("number"),
                    "question_excerpt": (q.get("text") or "")[:200],
                    "attempts": j.get("attempts", 0),
                    "last_error": j.get("last_error"),
                    "finished_at": j.get("finished_at"),
                }
            )
        return out


@pytest.fixture
def fake_db() -> FakeDatabase:
    return FakeDatabase()


@pytest.fixture
async def client(settings: Settings, fake_db: FakeDatabase):
    """HTTP client wired to the app with fake settings and a fake database."""
    from app.api.dependencies import get_db

    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = lambda: fake_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.fixture
def database_url_test() -> str:
    """Real PostgreSQL for integration tests; skipped unless DATABASE_URL_TEST is set."""
    uri = os.environ.get("DATABASE_URL_TEST")
    if not uri:
        pytest.skip("DATABASE_URL_TEST not set")
    return uri
