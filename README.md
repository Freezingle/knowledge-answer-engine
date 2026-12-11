# Knowledge Answer Engine

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![MongoDB](https://img.shields.io/badge/store-MongoDB-47A248)
![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230)

A Knowledge Answer Engine that processes a knowledge-based question bank, queues every question as an individual job, generates comprehensive, structured, and contextually accurate model answers using Google Gemini, stores generated answers permanently in MongoDB, and provides real-time generation progress and management through an admin API.

This is not a chatbot: there is no per-user conversation and no retrieval at request
time. Answers are generated once, ahead of time, by background workers, and every
generated answer is versioned by the content hash of the prompt that produced it.

## How it works

```
QuestionBankPSC.pdf  (private, supplied by you)
        │  app.ingestion.seed  (idempotent, content-hashed keys)
        ▼
  questions ──► jobs (lease queue, one job per question)
                   │
     ┌──────────┴───────────┐
     ▼                      ▼
 short lane            long lane
     │                      │
     └──────────┬───────────┘
                   ▼
                answers  ──►  FastAPI admin API
```

- **Independent lanes.** Short (5-mark) and long (10-mark) each have their own model,
  prompt, token budget and quota counter, so one lane can never exhaust another's
  provider quota. Section D (technical writing and case studies) is queued as `long`;
  only its prompt differs, chosen by topic (proposal / essay / views) or, for a case
  study, by subject.
- **Durable queue.** Jobs are claimed atomically with a lease in MongoDB, so a worker can
  be killed at any moment. A crashed lane is logged and restarted; expired leases are
  returned to the queue by a janitor.
- **Quota-aware scheduling.** Each lane enforces a requests-per-minute spacing and a
  persisted daily request cap. Counters live in MongoDB and reset on Gemini's quota
  clock (midnight Pacific time), so restarts never overshoot the provider limit.
- **Deadline planning.** The scheduler paces work against `ANSWER_DEADLINE_DAYS` and logs
  an error when the configured caps cannot finish the remaining bank in time.
- **Prompt versioning.** Master prompts are plain text files. Their content hash is
  stored on every answer as `prompt_version`, so regenerated answers are traceable.

## Features

- PDF question-bank ingestion with dry-run mode and idempotent re-seeding.
- Short- and long-answer generation with exam-specific prompt templates.
- Per-category rate limiting, daily quotas, retry backoff and timeout cooldowns.
- Crash-safe workers with heartbeats, leases and automatic resume.
- One-shot sample generation that never writes to MongoDB.
- Admin endpoints for health, readiness and generation progress.
- Fully containerized: one image runs both the API and the worker.

## Tech stack

Python 3.12 · FastAPI · Uvicorn · Pydantic Settings · PyMongo (async) · httpx ·
Google Gemini API · pypdf · pytest · Ruff · Docker Compose.

## Project layout

```
app/
├── api/               FastAPI routers, auth dependency, admin endpoints
├── core/              Settings, logging, admin-key security
├── db/                Mongo client and collection/index schema
├── ingestion/         PDF parser and question-bank seeder
├── worker/            Gemini client, scheduler, runner, pipeline, prompts, sample CLI
├── prompts/           Master short/long answer prompts (versioned by content hash)
└── main.py            API entrypoint
tests/                 Unit tests (offline) and Mongo integration tests
compose.yaml           API + worker services
Dockerfile             Single image for both services
sample_answers.txt     Example sample-generation report
```

## Quick start

### Prerequisites

- Python 3.12+
- A MongoDB database (MongoDB Atlas works well; the app needs no local MongoDB install)
- A Gemini API key with the model names you configure

### Run locally

```bash
git clone <your-fork-url> knowledge-answer-engine
cd knowledge-answer-engine

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env    # then set MONGODB_URI, ADMIN_API_KEY, GEMINI_* values
```

The question-bank PDF is not part of this repository. Put your own copy at
`docs/QuestionBankPSC.pdf` (ignored by git) or pass `--pdf <path>`.

Seed the bank (idempotent — safe to re-run):

```bash
python -m app.ingestion.seed --dry-run   # parse and report counts only
python -m app.ingestion.seed             # insert questions and queue jobs
```

Start the two long-running processes in separate terminals:

```bash
uvicorn app.main:app --reload            # API + docs at http://localhost:8000/docs
python -m app.worker.main                # generation worker (both lanes)
```

Check readiness and progress:

```bash
curl localhost:8000/ready
curl -H "X-Admin-Key: $ADMIN_API_KEY" localhost:8000/api/v1/admin/progress
```

To inspect model output before spending the real quota, generate one sample of each
type without touching MongoDB:

```bash
python -m app.worker.sample              # writes sample_answers.txt
python -m app.worker.sample --type long --out long_sample.txt
```

## Docker

The image is one deployable artifact that runs either process. `compose.yaml` starts
both from it:

| Service | Command | Ports | Restart policy |
|---|---|---|---|
| `api` | `uvicorn app.main:app --host 0.0.0.0 --port 8000` | `8000:8000` | `unless-stopped` |
| `worker` | `python -m app.worker.main` | none | `unless-stopped` |

What the image does:

- Based on `python:3.12-slim` with `PYTHONUNBUFFERED=1` (logs stream immediately).
- Copies `pyproject.toml` and `README.md` first and installs dependencies before copying
  source, so code edits rebuild without re-resolving packages.
- Copies `app/` only. The question-bank PDF is not baked in; mount it when you need to
  re-seed (see below).
- Runs as the non-root `appuser` in `/srv`.
- Contains no `.env` file (excluded by `.dockerignore`); configuration is injected at
  runtime.
- **Does not include MongoDB.** Both services connect to the database in `MONGODB_URI`.

The worker gets `stop_grace_period: 240s` so an in-flight Gemini request (180s timeout)
can finish during `docker compose down` instead of being cut off mid-call.

### First run

```bash
cp .env.example .env
# edit .env: MONGODB_URI, ADMIN_API_KEY, GEMINI_API_KEY and model names

docker compose build
docker compose run --rm worker python -m app.ingestion.seed
docker compose up -d
docker compose ps
curl localhost:8000/ready
```

Order matters only for convenience: starting the workers before seeding is also fine,
because the worker waits for jobs to appear in the queue.

If you are using MongoDB Atlas, allow the Docker host's public IP in the cluster's
network access list before starting the containers.

### Day-to-day commands

```bash
docker compose logs -f worker            # follow generation logs
docker compose logs -f api               # follow API logs
docker compose ps                        # service status
docker compose stop worker               # pause generation, keep containers
docker compose up -d worker              # resume
docker compose up -d --build             # rebuild and recreate after code changes
docker compose run --rm worker bash      # shell inside the image
docker compose down                      # stop everything (state stays in MongoDB)
```

Re-running the seeder is safe at any time, including after a container rebuild:

```bash
docker compose run --rm worker python -m app.ingestion.seed
```

To seed the bank, mount your own PDF into the container:

```bash
docker compose run --rm -v "$PWD/docs:/srv/docs:ro" worker \
  python -m app.ingestion.seed --pdf docs/QuestionBankPSC.pdf
```

To capture a sample report on the host, mount an output directory:

```bash
docker compose run --rm -v "$PWD/out:/srv/out" worker \
  python -m app.worker.sample --out out/sample_answers.txt
```

### Multiple workers

Because leases and daily counters live in MongoDB, several worker containers are safe:

```bash
docker compose up -d --scale worker=3
```

With a single API key, all workers share one daily budget per category. If your machines
use different keys, set a distinct `WORKER_QUOTA_OWNER` per machine so each key gets its
own allowance, and use `WORKER_CLAIM_DIRECTION` to decide whether workers answer the bank
top-down or bottom-up (duplicates remain impossible either way).

### Updating configuration

`env_file: .env` is read when a container is created, not on every restart. After editing
`.env`, recreate the services:

```bash
docker compose up -d --force-recreate
```

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Worker exits immediately | `GEMINI_API_KEY` is unset; the worker refuses to start without it. |
| `/ready` returns 503 | MongoDB is unreachable from inside the container. `localhost` there is the container, not your machine. Use Atlas, or `host.docker.internal:27017` with MongoDB listening on `0.0.0.0`. |
| Seeder can't find a PDF | The bank PDF is not in the repo or the image. Mount your own copy as shown above. |
| New env values ignored | Containers still use the old environment; run `docker compose up -d --force-recreate`. |
| Generation seems stalled | Check `docker compose logs -f worker` and `/api/v1/admin/progress`; the lane may simply be waiting for the next hourly batch. |

## Configuration

All settings are environment variables, annotated in [`.env.example`](.env.example). The
important ones:

| Variable | Purpose |
|---|---|
| `MONGODB_URI`, `MONGODB_DB_NAME` | Database connection and database name. |
| `ADMIN_API_KEY` | Shared secret for admin endpoints (`X-Admin-Key` header). |
| `GEMINI_API_KEY` | Provider key; the worker exits without it. |
| `GEMINI_MODEL_SHORT`, `GEMINI_MODEL_LONG` | Separate models per lane give separate daily quotas. |
| `GEMINI_*_THINKING_LEVEL`, `GEMINI_*_MAX_OUTPUT_TOKENS` | Per-lane generation budget. |
| `SHORT_/LONG_REQUESTS_PER_MINUTE`, `_REQUESTS_PER_DAY`, `_CONCURRENCY` | Quota ceilings the scheduler enforces. Defaults are the free-tier Flash limits. |
| `ANSWER_DEADLINE_DAYS` | Pacing target; the worker logs an error if the caps cannot meet it. |
| `SHORT_PROMPT_PATH`, `LONG_PROMPT_PATH` | Master prompt files (`{{question}}`, `{{subject}}`, `{{topic}}`). |
| `WORKER_HEARTBEAT_INTERVAL_S`, `WORKER_JOB_LEASE_S`, `WORKER_MAX_ATTEMPTS` | Worker liveness and retry policy. |
| `WORKER_RETRY_BASE_S`, `WORKER_TIMEOUT_COOLDOWN_S` | Backoff for 5xx/transport errors and timed-out requests. |
| `WORKER_CLAIM_DIRECTION`, `WORKER_QUOTA_OWNER` | Queue direction and quota scoping for multi-machine setups. |

At the free-tier defaults (5 RPM / 20 requests per day per model), the short bank of
1,768 questions takes about 89 days and the long bank of 1,043 questions about 53 days.
Tier 1 caps or higher complete the bank in hours.

## API endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | none | Process is up. |
| GET | `/ready` | none | MongoDB reachable (503 otherwise). |
| GET | `/api/v1/admin/ping` | `X-Admin-Key` | Verifies admin auth. |
| GET | `/api/v1/admin/progress` | `X-Admin-Key` | Generation totals, per-category daily usage, deadline risk and recent failed jobs (`?failed_limit=1..100`). |

Interactive API docs are served at `/docs`.

## Data model

| Collection | Contents |
|---|---|
| `questions` | Question bank plus generation status; keyed by a deterministic content hash. |
| `jobs` | Lease-based queue, one job per question. |
| `answers` | One answer per question, with `prompt_version` and generation metadata. |
| `generation_counters` | Persisted daily request counts per category (and quota owner). |
| `pipeline_state` | Generation start date and deadline plan. |
| `workers` | Heartbeats; stale records expire automatically. |

See [`app/db/schema.py`](app/db/schema.py) for fields and indexes.

## Quality checks

```bash
ruff check . && ruff format --check .
pytest
```

Tests never call real AI providers. Tests marked `integration` need a real MongoDB and
run only when `MONGODB_URI_TEST` is set.

## Contributing

Contributions are welcome.

1. Fork the repository and create a branch: `git checkout -b fix/scheduler-retry`.
2. Install the dev extras: `pip install -e ".[dev]"`.
3. Make the change, keep the existing style, and add tests for new behavior.
4. Run `ruff check . && ruff format --check . && pytest` before opening a pull request.
5. Describe the motivation and the verification you ran in the pull request.

Guidelines:

- Never commit `.env`, API keys, generated answers, or database dumps.
- Keep prompts in `app/prompts/` so answers remain versioned by content hash.
- Do not mock away the quota math or lease logic — those are the parts most likely to
  break silently.
- Report security issues privately instead of opening a public issue.

## License

This project is licensed under the MIT License.

You are free to use, copy, modify, merge, publish, distribute, sublicense, and sell copies of this software, subject to the conditions of the MIT License.

See the LICENSE file for the complete license text.

## Disclaimer

Generated answers are model output. They are designed to be exam-standard but may still
contain errors or omissions; review them before using them as study material or
publishing them.
