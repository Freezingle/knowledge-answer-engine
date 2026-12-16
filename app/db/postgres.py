"""PostgreSQL connection pool and repository operations (Psycopg 3 async)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from app.core.config import Settings
from app.db import schema

logger = logging.getLogger(__name__)


class Database:
    """Async PostgreSQL repository backed by a Psycopg connection pool."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def open(self, *, wait: bool = False) -> None:
        await self.pool.open(wait=wait)

    async def close(self) -> None:
        await self.pool.close()

    async def ping(self) -> bool:
        try:
            async with self.pool.connection() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception as exc:
            logger.warning("PostgreSQL ping failed: %s", type(exc).__name__)
            return False

    async def ensure_schema(self) -> None:
        async with self.pool.connection() as conn:
            for stmt in schema.SCHEMA_STATEMENTS:
                await conn.execute(stmt)
            await conn.commit()

    # -- Ingestion / seeding -------------------------------------------------------------

    async def upsert_question(self, doc: dict[str, Any]) -> tuple[int, bool]:
        """Insert a question if missing. Returns ``(id, inserted)``."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO questions (
                    question_key, section, subject_no, subject, topic,
                    question_type, marks, number, text, status, source,
                    created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (question_key) DO NOTHING
                RETURNING id
                """,
                (
                    doc["question_key"],
                    doc.get("section"),
                    doc.get("subject_no"),
                    doc.get("subject"),
                    doc.get("topic"),
                    doc["question_type"],
                    doc.get("marks"),
                    doc.get("number"),
                    doc["text"],
                    doc["status"],
                    doc.get("source"),
                    doc["created_at"],
                    doc["updated_at"],
                ),
            )
            row = await cur.fetchone()
            if row is not None:
                await conn.commit()
                return int(row["id"]), True
            cur = await conn.execute(
                "SELECT id FROM questions WHERE question_key = %s",
                (doc["question_key"],),
            )
            existing = await cur.fetchone()
            await conn.commit()
            return int(existing["id"]), False

    async def upsert_job(self, doc: dict[str, Any]) -> bool:
        """Insert a job if missing. Returns True if inserted."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO jobs (
                    question_key, question_id, question_type, status, priority,
                    attempts, available_at, lease_owner, lease_expires_at,
                    last_error, completed_by, created_at, updated_at, finished_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (question_key) DO NOTHING
                RETURNING id
                """,
                (
                    doc["question_key"],
                    doc.get("question_id"),
                    doc["question_type"],
                    doc["status"],
                    doc["priority"],
                    doc.get("attempts", 0),
                    doc["available_at"],
                    doc.get("lease_owner"),
                    doc.get("lease_expires_at"),
                    doc.get("last_error"),
                    doc.get("completed_by"),
                    doc["created_at"],
                    doc["updated_at"],
                    doc.get("finished_at"),
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
            return row is not None

    # -- Worker liveness -----------------------------------------------------------------

    async def beat_worker(
        self, worker_id: str, host: str, started_at: datetime, last_seen_at: datetime
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO workers (id, host, started_at, last_seen_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE
                SET host = EXCLUDED.host,
                    last_seen_at = EXCLUDED.last_seen_at
                """,
                (worker_id, host, started_at, last_seen_at),
            )
            await conn.commit()

    # -- Job queue & answers -------------------------------------------------------------

    async def claim_job(
        self,
        category: str,
        worker_id: str,
        lease_expires_at: datetime,
        now: datetime,
        direction: str = "forward",
    ) -> dict[str, Any] | None:
        jobs = await self.claim_jobs_batch(
            category,
            worker_id,
            lease_expires_at,
            now,
            batch_size=1,
            direction=direction,
        )
        return jobs[0] if jobs else None

    async def claim_jobs_batch(
        self,
        category: str,
        worker_id: str,
        lease_expires_at: datetime,
        now: datetime,
        *,
        batch_size: int = 1,
        direction: str = "forward",
    ) -> list[dict[str, Any]]:
        order_id = "DESC" if direction == "reverse" else "ASC"
        sql = f"""
            WITH next_jobs AS (
                SELECT id
                FROM jobs
                WHERE question_type = %s
                  AND status = %s
                  AND available_at <= %s
                ORDER BY priority ASC, available_at ASC, id {order_id}
                FOR UPDATE SKIP LOCKED
                LIMIT %s
            )
            UPDATE jobs j
            SET status = %s,
                lease_owner = %s,
                lease_expires_at = %s,
                updated_at = %s,
                attempts = j.attempts + 1
            FROM next_jobs
            WHERE j.id = next_jobs.id
            RETURNING j.*
        """
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                sql,
                (
                    category,
                    schema.JOB_STATUS_PENDING,
                    now,
                    max(1, int(batch_size)),
                    schema.JOB_STATUS_PROCESSING,
                    worker_id,
                    lease_expires_at,
                    now,
                ),
            )
            rows = await cur.fetchall()
            await conn.commit()
            return [dict(r) for r in rows]

    async def get_questions_by_keys(self, question_keys: list[str]) -> dict[str, dict[str, Any]]:
        if not question_keys:
            return {}
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM questions WHERE question_key = ANY(%s)",
                (question_keys,),
            )
            return {row["question_key"]: dict(row) for row in await cur.fetchall()}

    async def get_question(self, question_key: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM questions WHERE question_key = %s",
                (question_key,),
            )
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    async def has_answer(self, question_key: str) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM answers WHERE question_key = %s",
                (question_key,),
            )
            return (await cur.fetchone()) is not None

    async def save_answer(self, doc: dict[str, Any]) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO answers (
                    question_key, question_id, question_type, section, subject_no,
                    subject, topic, question, model, prompt_version, content,
                    word_count, char_count, finish_reason, usage, attempts,
                    duration_ms, generated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (question_key) DO UPDATE SET
                    question_id = EXCLUDED.question_id,
                    question_type = EXCLUDED.question_type,
                    section = EXCLUDED.section,
                    subject_no = EXCLUDED.subject_no,
                    subject = EXCLUDED.subject,
                    topic = EXCLUDED.topic,
                    question = EXCLUDED.question,
                    model = EXCLUDED.model,
                    prompt_version = EXCLUDED.prompt_version,
                    content = EXCLUDED.content,
                    word_count = EXCLUDED.word_count,
                    char_count = EXCLUDED.char_count,
                    finish_reason = EXCLUDED.finish_reason,
                    usage = EXCLUDED.usage,
                    attempts = EXCLUDED.attempts,
                    duration_ms = EXCLUDED.duration_ms,
                    generated_at = EXCLUDED.generated_at
                """,
                (
                    doc["question_key"],
                    doc.get("question_id"),
                    doc["question_type"],
                    doc.get("section"),
                    doc.get("subject_no"),
                    doc.get("subject"),
                    doc.get("topic"),
                    doc["question"],
                    doc["model"],
                    doc["prompt_version"],
                    doc["content"],
                    doc["word_count"],
                    doc["char_count"],
                    doc.get("finish_reason"),
                    Jsonb(doc.get("usage") or {}),
                    doc.get("attempts", 1),
                    doc["duration_ms"],
                    doc["generated_at"],
                ),
            )
            await conn.commit()

    async def mark_job_done(
        self, job_id: int, question_key: str, completed_by: str, now: datetime
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE jobs
                SET status = %s,
                    finished_at = %s,
                    completed_by = %s,
                    updated_at = %s,
                    lease_owner = NULL,
                    lease_expires_at = NULL
                WHERE id = %s
                """,
                (schema.JOB_STATUS_DONE, now, completed_by, now, job_id),
            )
            await conn.execute(
                "UPDATE questions SET status = %s, updated_at = %s WHERE question_key = %s",
                (schema.QUESTION_STATUS_ANSWERED, now, question_key),
            )
            await conn.commit()

    async def requeue_job(
        self,
        job_id: int,
        error: str,
        available_at: datetime,
        now: datetime,
        *,
        refund_attempt: bool = False,
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE jobs
                SET status = %s,
                    available_at = %s,
                    last_error = %s,
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    updated_at = %s,
                    attempts = CASE WHEN %s THEN GREATEST(0, attempts - 1) ELSE attempts END
                WHERE id = %s
                """,
                (
                    schema.JOB_STATUS_PENDING,
                    available_at,
                    error[:500],
                    now,
                    refund_attempt,
                    job_id,
                ),
            )
            await conn.commit()

    async def fail_job(self, job_id: int, question_key: str, error: str, now: datetime) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE jobs
                SET status = %s,
                    last_error = %s,
                    finished_at = %s,
                    updated_at = %s,
                    lease_owner = NULL,
                    lease_expires_at = NULL
                WHERE id = %s
                """,
                (schema.JOB_STATUS_FAILED, error[:500], now, now, job_id),
            )
            await conn.execute(
                "UPDATE questions SET status = %s, updated_at = %s WHERE question_key = %s",
                (schema.QUESTION_STATUS_FAILED, now, question_key),
            )
            await conn.commit()

    async def recover_expired_leases(self, now: datetime, max_attempts: int) -> int:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, question_key, attempts
                FROM jobs
                WHERE status = %s AND lease_expires_at < %s
                FOR UPDATE SKIP LOCKED
                """,
                (schema.JOB_STATUS_PROCESSING, now),
            )
            expired = await cur.fetchall()
            recovered = 0
            for job in expired:
                if int(job["attempts"] or 0) >= max_attempts:
                    await conn.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            last_error = 'lease expired after max attempts',
                            finished_at = %s,
                            updated_at = %s,
                            lease_owner = NULL,
                            lease_expires_at = NULL
                        WHERE id = %s
                        """,
                        (schema.JOB_STATUS_FAILED, now, now, job["id"]),
                    )
                    await conn.execute(
                        "UPDATE questions SET status = %s, updated_at = %s WHERE question_key = %s",
                        (schema.QUESTION_STATUS_FAILED, now, job["question_key"]),
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            available_at = %s,
                            last_error = 'lease expired',
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            updated_at = %s
                        WHERE id = %s
                        """,
                        (schema.JOB_STATUS_PENDING, now, now, job["id"]),
                    )
                    recovered += 1
            await conn.commit()
            return recovered

    # -- Daily quota & planner -----------------------------------------------------------

    async def reserve_quota(
        self,
        *,
        counter_id: str,
        day: str,
        category: str,
        owner: str | None,
        model: str,
        limit: int,
        now: datetime,
    ) -> bool:
        """Atomically reserve one quota slot; return False if daily limit is already reached."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO generation_counters (
                    id, day, category, owner, model, requests, succeeded, failed,
                    prompt_tokens, candidate_tokens, created_at
                )
                VALUES (%s, %s, %s, %s, %s, 1, 0, 0, 0, 0, %s)
                ON CONFLICT (id) DO UPDATE
                SET requests = generation_counters.requests + 1
                WHERE generation_counters.requests < %s
                RETURNING requests
                """,
                (counter_id, day, category, owner, model, now, limit),
            )
            row = await cur.fetchone()
            await conn.commit()
            return row is not None

    async def release_quota(self, counter_id: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE generation_counters
                SET requests = requests - 1
                WHERE id = %s AND requests > 0
                """,
                (counter_id,),
            )
            await conn.commit()

    async def record_quota_success(
        self, counter_id: str, prompt_tokens: int, candidate_tokens: int
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE generation_counters
                SET succeeded = succeeded + 1,
                    prompt_tokens = prompt_tokens + %s,
                    candidate_tokens = candidate_tokens + %s
                WHERE id = %s
                """,
                (prompt_tokens, candidate_tokens, counter_id),
            )
            await conn.commit()

    async def record_quota_failure(self, counter_id: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE generation_counters SET failed = failed + 1 WHERE id = %s",
                (counter_id,),
            )
            await conn.commit()

    async def upsert_plan(
        self,
        plan_id: str,
        started_at: datetime,
        deadline_at: datetime,
        deadline_days: int,
        now: datetime,
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO pipeline_state (id, started_at, deadline_at, deadline_days, created_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE
                SET deadline_at = EXCLUDED.deadline_at,
                    deadline_days = EXCLUDED.deadline_days
                """,
                (plan_id, started_at, deadline_at, deadline_days, now),
            )
            await conn.commit()

    async def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM pipeline_state WHERE id = %s",
                (plan_id,),
            )
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    async def count_remaining_jobs(self, category: str) -> int:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT COUNT(*) AS n
                FROM jobs
                WHERE question_type = %s AND status IN (%s, %s)
                """,
                (category, schema.JOB_STATUS_PENDING, schema.JOB_STATUS_PROCESSING),
            )
            row = await cur.fetchone()
            return int(row["n"]) if row else 0

    async def count_done_jobs_since(
        self, category: str, since: datetime, completed_by: str | None = None
    ) -> int:
        async with self.pool.connection() as conn:
            if completed_by:
                cur = await conn.execute(
                    """
                    SELECT COUNT(*) AS n
                    FROM jobs
                    WHERE question_type = %s
                      AND status = %s
                      AND finished_at >= %s
                      AND completed_by = %s
                    """,
                    (category, schema.JOB_STATUS_DONE, since, completed_by),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT COUNT(*) AS n
                    FROM jobs
                    WHERE question_type = %s AND status = %s AND finished_at >= %s
                    """,
                    (category, schema.JOB_STATUS_DONE, since),
                )
            row = await cur.fetchone()
            return int(row["n"]) if row else 0

    # -- Progress API --------------------------------------------------------------------

    async def get_progress_snapshot(self, day: str) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            q_cur = await conn.execute(
                """
                SELECT question_type, status, COUNT(*) AS n
                FROM questions
                GROUP BY question_type, status
                """
            )
            q_rows = await q_cur.fetchall()

            j_cur = await conn.execute(
                """
                SELECT question_type, status, COUNT(*) AS n
                FROM jobs
                GROUP BY question_type, status
                """
            )
            j_rows = await j_cur.fetchall()

            c_cur = await conn.execute(
                """
                SELECT category,
                       COALESCE(SUM(requests), 0) AS requests,
                       COALESCE(SUM(succeeded), 0) AS succeeded,
                       COALESCE(SUM(failed), 0) AS failed,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(candidate_tokens), 0) AS candidate_tokens
                FROM generation_counters
                WHERE day = %s
                GROUP BY category
                """,
                (day,),
            )
            c_rows = await c_cur.fetchall()

            a_cur = await conn.execute("SELECT COUNT(*) AS n FROM answers")
            a_row = await a_cur.fetchone()

        return {
            "questions": [dict(r) for r in q_rows],
            "jobs": [dict(r) for r in j_rows],
            "counters": {r["category"]: dict(r) for r in c_rows},
            "answers_stored": int(a_row["n"]) if a_row else 0,
        }

    async def get_failed_jobs(self, limit: int) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT j.question_key,
                       j.question_type,
                       q.subject,
                       q.topic,
                       q.number,
                       LEFT(COALESCE(q.text, ''), 200) AS question_excerpt,
                       j.attempts,
                       j.last_error,
                       j.finished_at
                FROM jobs j
                LEFT JOIN questions q ON q.question_key = j.question_key
                WHERE j.status = %s
                ORDER BY j.finished_at DESC NULLS LAST
                LIMIT %s
                """,
                (schema.JOB_STATUS_FAILED, limit),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_widget_snapshot(self) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            q_cur = await conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN status = 'answered' THEN 1 ELSE 0 END) AS answered,
                       SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) AS queued,
                       SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                       SUM(CASE WHEN question_type = 'short' THEN 1 ELSE 0 END) AS short_total,
                       SUM(
                           CASE WHEN question_type = 'short' AND status = 'answered'
                           THEN 1 ELSE 0 END
                       ) AS short_answered,
                       SUM(CASE WHEN question_type = 'long' THEN 1 ELSE 0 END) AS long_total,
                       SUM(
                           CASE WHEN question_type = 'long' AND status = 'answered'
                           THEN 1 ELSE 0 END
                       ) AS long_answered
                FROM questions
                """
            )
            q_row = dict((await q_cur.fetchone()) or {})

            w_cur = await conn.execute(
                "SELECT id, last_seen_at FROM workers ORDER BY last_seen_at DESC LIMIT 1"
            )
            w_row = await w_cur.fetchone()

            a_cur = await conn.execute("SELECT MAX(generated_at) AS latest_answer_at FROM answers")
            a_row = await a_cur.fetchone()

            e_cur = await conn.execute(
                """
                SELECT last_error, updated_at
                FROM jobs
                WHERE status = 'pending' AND last_error IS NOT NULL
                ORDER BY updated_at DESC
                LIMIT 1
                """
            )
            e_row = await e_cur.fetchone()

        return {
            "counts": q_row,
            "worker": dict(w_row) if w_row else None,
            "latest_answer_at": a_row["latest_answer_at"] if a_row else None,
            "latest_pending_error": dict(e_row) if e_row else None,
        }

    # -- Portal read endpoints -----------------------------------------------------------

    async def get_portal_subjects_raw(self) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT a.subject_no,
                       MIN(a.subject) AS subject,
                       MIN(a.section) AS section,
                       COALESCE(MAX(q.paper), 2) AS paper,
                       a.topic,
                       SUM(CASE WHEN a.question_type = 'short' THEN 1 ELSE 0 END) AS short_count,
                       SUM(CASE WHEN a.question_type = 'long' THEN 1 ELSE 0 END) AS long_count,
                       SUM(CASE WHEN q.is_free_sample THEN 1 ELSE 0 END) AS free_count
                FROM answers a
                LEFT JOIN questions q ON q.question_key = a.question_key
                WHERE a.content IS NOT NULL AND btrim(a.content) <> ''
                GROUP BY a.subject_no, a.topic
                ORDER BY a.subject_no ASC, a.topic ASC
                """
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_portal_subject_topics_raw(self, subject_no: int) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT a.subject,
                       a.section,
                       COALESCE(MAX(q.paper), 2) AS paper,
                       a.topic,
                       SUM(CASE WHEN a.question_type = 'short' THEN 1 ELSE 0 END) AS short_count,
                       SUM(CASE WHEN a.question_type = 'long' THEN 1 ELSE 0 END) AS long_count,
                       SUM(CASE WHEN q.is_free_sample THEN 1 ELSE 0 END) AS free_count
                FROM answers a
                LEFT JOIN questions q ON q.question_key = a.question_key
                WHERE a.subject_no = %s AND a.content IS NOT NULL AND btrim(a.content) <> ''
                GROUP BY a.subject, a.section, a.topic
                """,
                (subject_no,),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_portal_topic_answers(
        self, subject_no: int, *, topic_prefix: str | None = None, exact_topic: str | None = None
    ) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            if topic_prefix is not None:
                cur = await conn.execute(
                    """
                    SELECT a.id,
                           a.question_id,
                           a.question_type,
                           a.section,
                           a.subject,
                           a.topic,
                           a.question,
                           a.content,
                           a.word_count,
                           a.model,
                           a.generated_at,
                           q.number AS question_number,
                           COALESCE(q.paper, 2) AS paper,
                           COALESCE(q.is_free_sample, FALSE) AS is_free_sample
                    FROM answers a
                    LEFT JOIN questions q ON q.question_key = a.question_key
                    WHERE a.subject_no = %s
                      AND a.content IS NOT NULL
                      AND btrim(a.content) <> ''
                      AND (a.topic = %s OR a.topic LIKE %s)
                    ORDER BY CASE a.question_type WHEN 'short' THEN 0 WHEN 'long' THEN 1 ELSE 2 END,
                             COALESCE(q.number, a.question_id, a.id) ASC,
                             a.id ASC
                    """,
                    (subject_no, topic_prefix, topic_prefix + " %"),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT a.id,
                           a.question_id,
                           a.question_type,
                           a.section,
                           a.subject,
                           a.topic,
                           a.question,
                           a.content,
                           a.word_count,
                           a.model,
                           a.generated_at,
                           q.number AS question_number,
                           COALESCE(q.paper, 2) AS paper,
                           COALESCE(q.is_free_sample, FALSE) AS is_free_sample
                    FROM answers a
                    LEFT JOIN questions q ON q.question_key = a.question_key
                    WHERE a.subject_no = %s
                      AND a.content IS NOT NULL
                      AND btrim(a.content) <> ''
                      AND a.topic = %s
                    ORDER BY CASE a.question_type WHEN 'short' THEN 0 WHEN 'long' THEN 1 ELSE 2 END,
                             COALESCE(q.number, a.question_id, a.id) ASC,
                             a.id ASC
                    """,
                    (subject_no, exact_topic or ""),
                )
            return [dict(r) for r in await cur.fetchall()]


def create_database(settings: Settings) -> Database:
    """Create the async PostgreSQL repository (pool opens lazily via ``open()``)."""
    pool = AsyncConnectionPool(
        conninfo=settings.database_url.get_secret_value(),
        min_size=settings.postgres_pool_min_size,
        max_size=settings.postgres_pool_max_size,
        open=False,
        kwargs={
            "row_factory": dict_row,
            "connect_timeout": int(settings.postgres_connect_timeout_s),
            "application_name": "loksewa-ai",
        },
    )
    return Database(pool)


async def ping(db: Database) -> bool:
    """Return True if PostgreSQL answers a ping; never raises."""
    return await db.ping()
