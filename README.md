# LoksewaAI

Batch pipeline that generates examination-standard answers for an existing Loksewa question
bank using Gemini, stores them permanently in MongoDB, and serves them to admins (and later
students). See the architecture notes (v0.5) for the full design.

## Status

Milestone 1 (foundation): settings, async MongoDB client, FastAPI app with health/readiness
endpoints, admin-key guard, worker skeleton with heartbeat and graceful shutdown.

Milestone 2 (answer generation): question-bank ingestion, MongoDB queue, Gemini short/long
lanes with per-category quota enforcement, lease recovery and deadline feasibility planning.
No answer-serving API yet; answers are written straight to MongoDB.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then edit MONGODB_URI and ADMIN_API_KEY

uvicorn app.main:app --reload            # API on http://localhost:8000/docs
python -m app.worker.main                # worker (separate terminal)
```

## Answer generation

The worker answers the question bank in two independent lanes: `short` questions use
`GEMINI_MODEL_SHORT`, `long` questions use `GEMINI_MODEL_LONG`. Each lane has its own
RPM spacing and persisted daily request cap (`SHORT_*` / `LONG_*`), so the provider
quota for one category is never consumed by the other.

```bash
python -m app.ingestion.seed              # parse docs/QuestionBankPSC.pdf -> questions + jobs
python -m app.ingestion.seed --dry-run    # parse and report counts only
python -m app.worker.main                 # run both lanes 24/7
```

Seeding is idempotent: re-running only adds questions that are not already present.
Section D questions are skipped. `SHORT_REQUESTS_PER_DAY` / `LONG_REQUESTS_PER_DAY`
default to the free-tier Flash limits (5 RPM / 20 RPD per model), which completes the
short bank in ~89 days and the long bank in ~53 days. Raise them for Tier 1 to finish
in hours. The scheduler runs each lane at that cap and logs an error if the cap cannot
clear the remaining bank within `ANSWER_DEADLINE_DAYS` (default 90). Restarts are safe:
request counts and job leases live in MongoDB. A crashed lane is logged and restarted
automatically; prompt files are validated before any job is processed.

Master prompts are `app/prompts/short_answer.txt` and `app/prompts/long_answer.txt`
(placeholders `{{question}}`, `{{subject}}`, `{{topic}}`). Their content hash is stored
on every answer as `prompt_version`.

Collections: `questions` (bank + status), `jobs` (lease queue), `answers` (one per
question), `generation_counters` (daily quota), `pipeline_state` (deadline plan),
`workers` (heartbeat). See `app/db/schema.py` for fields and indexes.

## Endpoints (milestone 1)

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | none | Process is up |
| GET | `/ready` | none | MongoDB reachable (503 otherwise) |
| GET | `/api/v1/admin/ping` | `X-Admin-Key` | Verifies admin auth |
| GET | `/api/v1/admin/progress` | `X-Admin-Key` | Generation totals, per-category daily usage, deadline risk, recent failed jobs (`?failed_limit=1..100`) |

## Quality checks

```bash
ruff check . && ruff format --check .
pytest
```

Tests never call real AI providers. Tests marked `integration` need a real MongoDB and run
only when `MONGODB_URI_TEST` is set.

## Docker

```bash
docker compose up --build
```

Runs the API and the worker from the same image with different commands.
