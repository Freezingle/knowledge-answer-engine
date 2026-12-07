from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app.core.config import get_settings
from app.main import create_app
from tests.conftest import TEST_ADMIN_KEY

ADMIN_HEADERS = {"X-Admin-Key": TEST_ADMIN_KEY}


class FakeCursor:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = list(docs)

    def sort(self, field: str, direction: int) -> "FakeCursor":
        self.docs.sort(key=lambda doc: doc.get(field), reverse=direction < 0)
        return self

    def limit(self, count: int) -> "FakeCursor":
        self.docs = self.docs[:count]
        return self

    async def to_list(self, length: int | None = None) -> list[dict]:
        return self.docs[:length] if length else self.docs


def _matches(doc: dict, query: dict) -> bool:
    for field, expected in query.items():
        actual = doc.get(field)
        if isinstance(expected, dict):
            if "$in" in expected and actual not in expected["$in"]:
                return False
        elif actual != expected:
            return False
    return True


class FakeCollection:
    def __init__(self, docs: list[dict] | None = None) -> None:
        self.docs = list(docs or [])

    async def count_documents(self, query: dict) -> int:
        return sum(1 for doc in self.docs if _matches(doc, query))

    async def find_one(self, query: dict) -> dict | None:
        return next((doc for doc in self.docs if _matches(doc, query)), None)

    def find(self, query: dict, projection: dict | None = None) -> FakeCursor:
        return FakeCursor([doc for doc in self.docs if _matches(doc, query)])


class FakeDatabase:
    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}

    def __getitem__(self, name: str) -> FakeCollection:
        return self.collections.setdefault(name, FakeCollection())

    def seed(self, name: str, docs: list[dict]) -> None:
        self.collections[name] = FakeCollection(docs)


@pytest.fixture
def progress_db() -> FakeDatabase:
    now = datetime.now(UTC)
    db = FakeDatabase()
    db.seed(
        "pipeline_state",
        [
            {
                "_id": "generation_plan",
                "started_at": now,
                "deadline_at": now + timedelta(days=60),
            }
        ],
    )
    db.seed(
        "questions",
        [
            {
                "question_key": "s1",
                "question_type": "short",
                "status": "answered",
                "subject": "Computer Networks",
                "topic": "1.2 Link Layer",
                "number": 1,
                "text": "What is ARP?",
            },
            {
                "question_key": "s2",
                "question_type": "short",
                "status": "answered",
                "subject": "Computer Networks",
                "topic": "1.2 Link Layer",
                "number": 2,
                "text": "Explain MAC addressing.",
            },
            {
                "question_key": "s3",
                "question_type": "short",
                "status": "failed",
                "subject": "Computer Networks",
                "topic": "1.3 Network Layer",
                "number": 1,
                "text": "Explain IPv4 fragmentation in detail.",
            },
            {
                "question_key": "s4",
                "question_type": "short",
                "status": "queued",
                "subject": "Computer Networks",
                "topic": "1.3 Network Layer",
                "number": 2,
                "text": "What is CIDR?",
            },
            {
                "question_key": "l1",
                "question_type": "long",
                "status": "answered",
                "subject": "Computer Networks",
                "topic": "1.1 Protocol Stack",
                "number": 1,
                "text": "Explain the OSI reference model.",
            },
            {
                "question_key": "l2",
                "question_type": "long",
                "status": "queued",
                "subject": "Computer Networks",
                "topic": "1.1 Protocol Stack",
                "number": 2,
                "text": "Explain TCP/IP and compare it with OSI.",
            },
        ],
    )
    db.seed(
        "jobs",
        [
            {"question_key": "s4", "question_type": "short", "status": "pending"},
            {"question_key": "l2", "question_type": "long", "status": "pending"},
            {
                "question_key": "s3",
                "question_type": "short",
                "status": "failed",
                "attempts": 3,
                "last_error": "provider rejected the model",
                "finished_at": now - timedelta(minutes=5),
            },
        ],
    )
    db.seed(
        "generation_counters",
        [
            {
                "_id": "short:today",
                "day": now.strftime("%Y-%m-%d"),
                "category": "short",
                "requests": 4,
                "succeeded": 2,
                "failed": 1,
                "prompt_tokens": 120,
                "candidate_tokens": 300,
            }
        ],
    )
    db.seed(
        "answers",
        [
            {"question_key": "s1"},
            {"question_key": "s2"},
            {"question_key": "l1"},
        ],
    )
    return db


@pytest.fixture
async def progress_client(settings, progress_db):
    from app.api.dependencies import get_db

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = lambda: progress_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def test_progress_requires_admin_key(progress_client):
    assert (await progress_client.get("/api/v1/admin/progress")).status_code == 401


async def test_progress_reports_totals_and_per_category_usage(progress_client):
    response = await progress_client.get("/api/v1/admin/progress", headers=ADMIN_HEADERS)

    assert response.status_code == 200
    body = response.json()

    assert body["totals"] == {
        "total_questions": 6,
        "answered": 3,
        "failed": 1,
        "pending": 2,
        "processing": 0,
        "percent_complete": 50.0,
        "answers_stored": 3,
    }
    assert body["deadline"]["days_left"] in {59, 60}
    assert body["deadline"]["at_risk"] is False

    short = body["categories"]["short"]
    assert short["questions"] == {"total": 4, "answered": 2, "failed": 1}
    assert short["queue"] == {"pending": 1, "processing": 0}
    assert short["today"]["requests"] == 4
    assert short["today"]["succeeded"] == 2
    assert short["today"]["daily_cap"] == 20
    assert short["model"] == "gemini-3.5-flash"

    long = body["categories"]["long"]
    assert long["questions"] == {"total": 2, "answered": 1, "failed": 0}
    assert long["today"]["requests"] == 0


async def test_progress_lists_failed_jobs_with_question_context(progress_client):
    response = await progress_client.get(
        "/api/v1/admin/progress", headers=ADMIN_HEADERS, params={"failed_limit": 5}
    )

    [failed] = response.json()["failed_jobs"]
    assert failed["question_key"] == "s3"
    assert failed["question_type"] == "short"
    assert failed["subject"] == "Computer Networks"
    assert failed["topic"] == "1.3 Network Layer"
    assert failed["number"] == 1
    assert failed["attempts"] == 3
    assert failed["last_error"] == "provider rejected the model"
    assert failed["question_excerpt"].startswith("Explain IPv4 fragmentation")


async def test_failed_limit_must_be_in_range(progress_client):
    response = await progress_client.get(
        "/api/v1/admin/progress", headers=ADMIN_HEADERS, params={"failed_limit": 0}
    )
    assert response.status_code == 422
