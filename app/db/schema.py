"""MongoDB schema for the answer-generation pipeline.

Collections
-----------
``questions``
    One document per extracted question. ``question_key`` is a deterministic hash of
    section/subject/topic/type/number/text, so re-seeding is idempotent. Questions are
    shared with the future API; ``status`` mirrors the queue for cheap filtering.

``jobs``
    Work queue, one job per question. Claimed atomically with a lease, so several
    workers can run at once without generating the same answer twice.

``answers``
    Generated answers, one per question (unique ``question_key``). Upserts make retries
    safe. The prompt content hash records which master prompt produced the answer.

``generation_counters``
    Per quota day, per category (``short``/``long``) request counts, optionally scoped
    by quota ``owner`` when several machines use different API keys against one
    database. Persisted so a worker restart does not overshoot the daily quota.

``pipeline_state``
    Singleton plan document: when generation started and the hard deadline that the
    scheduler paces against.

``workers``
    Liveness records written by the heartbeat.

All timestamps are timezone-aware UTC.
"""

from pymongo import ASCENDING, DESCENDING, IndexModel
from pymongo.asynchronous.database import AsyncDatabase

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


def question_indexes() -> list[IndexModel]:
    return [
        IndexModel([("question_key", ASCENDING)], unique=True, name="uq_question_key"),
        IndexModel(
            [("question_type", ASCENDING), ("status", ASCENDING)],
            name="ix_type_status",
        ),
        IndexModel(
            [("section", ASCENDING), ("subject_no", ASCENDING), ("topic", ASCENDING)],
            name="ix_source_order",
        ),
        IndexModel(
            [("question_type", ASCENDING), ("section", ASCENDING), ("subject_no", ASCENDING)],
            name="ix_type_section_subject",
        ),
    ]


def job_indexes() -> list[IndexModel]:
    return [
        IndexModel([("question_key", ASCENDING)], unique=True, name="uq_job_question"),
        IndexModel(
            [
                ("status", ASCENDING),
                ("question_type", ASCENDING),
                ("available_at", ASCENDING),
                ("priority", ASCENDING),
            ],
            name="ix_claim",
        ),
        IndexModel([("lease_expires_at", ASCENDING)], name="ix_lease_expiry"),
        # Cheap counts for the scheduler (remaining, answered today, per category).
        IndexModel(
            [("question_type", ASCENDING), ("status", ASCENDING), ("finished_at", ASCENDING)],
            name="ix_type_status_finished",
        ),
    ]


def answer_indexes() -> list[IndexModel]:
    return [
        IndexModel([("question_key", ASCENDING)], unique=True, name="uq_answer_question"),
        IndexModel(
            [("question_type", ASCENDING), ("generated_at", DESCENDING)],
            name="ix_type_generated",
        ),
    ]


def counter_indexes() -> list[IndexModel]:
    return [
        IndexModel([("day", ASCENDING), ("category", ASCENDING)], name="ix_day_category"),
    ]


async def ensure_schema(db: AsyncDatabase) -> None:
    """Create all indexes. Safe to call on every worker start."""
    await db[QUESTIONS].create_indexes(question_indexes())
    await db[JOBS].create_indexes(job_indexes())
    await db[ANSWERS].create_indexes(answer_indexes())
    await db[GENERATION_COUNTERS].create_indexes(counter_indexes())
    await db[WORKERS].create_index("last_seen_at", expireAfterSeconds=3600, name="ttl_last_seen")
