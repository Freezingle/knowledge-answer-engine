"""PostgreSQL schema for the answer-generation pipeline.

Tables
------
``questions``
    One row per extracted question. ``question_key`` is a deterministic hash of
    section/subject/topic/type/number/text, so re-seeding is idempotent.

``jobs``
    Work queue, one job per question. Claimed atomically via ``FOR UPDATE SKIP LOCKED``
    with a lease, so several workers can run at once without generating the same answer twice.

``answers``
    Generated answers, one per question (unique ``question_key``). Upserts make retries
    safe. The prompt content hash records which master prompt produced the answer.

``generation_counters``
    Per quota day, per category (``short``/``long``) request counts, optionally scoped
    by quota ``owner`` when several machines use different API keys against one
    database. Persisted so a worker restart does not overshoot the daily quota.

``pipeline_state``
    Singleton plan row: when generation started and the hard deadline that the
    scheduler paces against.

``workers``
    Liveness records written by the heartbeat.

All timestamps are timezone-aware UTC (``TIMESTAMPTZ``).
"""

from __future__ import annotations

QUESTIONS = "questions"
JOBS = "jobs"
ANSWERS = "answers"
GENERATION_COUNTERS = "generation_counters"
PIPELINE_STATE = "pipeline_state"
WORKERS = "workers"

PLAN_DOC_ID = "generation_plan"

# Question lifecycle: queued -> answered, or queued -> failed after max attempts.
QUESTION_STATUS_QUEUED = "queued"
QUESTION_STATUS_ANSWERED = "answered"
QUESTION_STATUS_FAILED = "failed"

JOB_STATUS_PENDING = "pending"
JOB_STATUS_PROCESSING = "processing"
JOB_STATUS_DONE = "done"
JOB_STATUS_FAILED = "failed"

# Two types only, one per answer lane. Section D (technical writing, case study) is
# queued as ``long`` as well; its prompt is chosen by topic, not by type.
QUESTION_TYPE_SHORT = "short"
QUESTION_TYPE_LONG = "long"
QUESTION_TYPES = (QUESTION_TYPE_SHORT, QUESTION_TYPE_LONG)

# The only section with per-style long prompts (technical writing, case study).
SECTION_D = "D"

SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS questions (
        id BIGSERIAL PRIMARY KEY,
        question_key TEXT NOT NULL UNIQUE,
        section TEXT,
        subject_no INTEGER,
        subject TEXT,
        topic TEXT,
        question_type TEXT NOT NULL,
        marks INTEGER,
        number INTEGER,
        text TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        source TEXT,
        paper INTEGER NOT NULL DEFAULT 2,
        is_free_sample BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    "ALTER TABLE questions ADD COLUMN IF NOT EXISTS paper INTEGER NOT NULL DEFAULT 2",
    "ALTER TABLE questions ADD COLUMN IF NOT EXISTS is_free_sample BOOLEAN NOT NULL DEFAULT FALSE",
    (
        "CREATE INDEX IF NOT EXISTS ix_questions_free_sample "
        "ON questions (subject_no, topic) WHERE is_free_sample = TRUE"
    ),
    "CREATE INDEX IF NOT EXISTS ix_questions_type_status ON questions (question_type, status)",
    (
        "CREATE INDEX IF NOT EXISTS ix_questions_source_order "
        "ON questions (section, subject_no, topic)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS ix_questions_type_section_subject "
        "ON questions (question_type, section, subject_no)"
    ),
    """
    CREATE TABLE IF NOT EXISTS jobs (
        id BIGSERIAL PRIMARY KEY,
        question_key TEXT NOT NULL UNIQUE REFERENCES questions(question_key) ON DELETE CASCADE,
        question_id BIGINT REFERENCES questions(id) ON DELETE CASCADE,
        question_type TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        priority INTEGER NOT NULL DEFAULT 1,
        attempts INTEGER NOT NULL DEFAULT 0,
        available_at TIMESTAMPTZ NOT NULL,
        lease_owner TEXT,
        lease_expires_at TIMESTAMPTZ,
        last_error TEXT,
        completed_by TEXT,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        finished_at TIMESTAMPTZ
    )
    """,
    (
        "CREATE INDEX IF NOT EXISTS ix_jobs_claim "
        "ON jobs (status, question_type, available_at, priority, id)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS ix_jobs_lease_expiry "
        "ON jobs (lease_expires_at) WHERE status = 'processing'"
    ),
    (
        "CREATE INDEX IF NOT EXISTS ix_jobs_type_status_finished "
        "ON jobs (question_type, status, finished_at)"
    ),
    """
    CREATE TABLE IF NOT EXISTS answers (
        id BIGSERIAL PRIMARY KEY,
        question_key TEXT NOT NULL UNIQUE REFERENCES questions(question_key) ON DELETE CASCADE,
        question_id BIGINT REFERENCES questions(id) ON DELETE CASCADE,
        question_type TEXT NOT NULL,
        section TEXT,
        subject_no INTEGER,
        subject TEXT,
        topic TEXT,
        question TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        content TEXT NOT NULL,
        word_count INTEGER NOT NULL,
        char_count INTEGER NOT NULL,
        finish_reason TEXT,
        usage JSONB NOT NULL DEFAULT '{}'::jsonb,
        attempts INTEGER NOT NULL DEFAULT 1,
        duration_ms DOUBLE PRECISION NOT NULL,
        generated_at TIMESTAMPTZ NOT NULL
    )
    """,
    (
        "CREATE INDEX IF NOT EXISTS ix_answers_type_generated "
        "ON answers (question_type, generated_at DESC)"
    ),
    """
    CREATE TABLE IF NOT EXISTS generation_counters (
        id TEXT PRIMARY KEY,
        day TEXT NOT NULL,
        category TEXT NOT NULL,
        owner TEXT,
        model TEXT,
        requests INTEGER NOT NULL DEFAULT 0,
        succeeded INTEGER NOT NULL DEFAULT 0,
        failed INTEGER NOT NULL DEFAULT 0,
        prompt_tokens BIGINT NOT NULL DEFAULT 0,
        candidate_tokens BIGINT NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_counters_day_category ON generation_counters (day, category)",
    """
    CREATE TABLE IF NOT EXISTS pipeline_state (
        id TEXT PRIMARY KEY,
        started_at TIMESTAMPTZ NOT NULL,
        deadline_at TIMESTAMPTZ NOT NULL,
        deadline_days INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workers (
        id TEXT PRIMARY KEY,
        host TEXT NOT NULL,
        started_at TIMESTAMPTZ NOT NULL,
        last_seen_at TIMESTAMPTZ NOT NULL
    )
    """,
]


async def ensure_schema(db) -> None:
    """Create all tables and indexes. Safe to call on every worker start."""
    await db.ensure_schema()
