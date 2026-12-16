"""Read-only portal endpoints serving subjects, topics, and generated answers."""

from __future__ import annotations

import re
from urllib.parse import quote, unquote

from fastapi import APIRouter, HTTPException

from app.api.dependencies import AdminOnly, Db

router = APIRouter(prefix="/portal", tags=["portal"], dependencies=[AdminOnly])

_CODE_RE = re.compile(r"^\d+(\.\d+)*$")


def _topic_code(topic: str) -> str:
    parts = topic.strip().split()
    return parts[0] if parts else ""


def _topic_title(topic: str) -> str:
    trimmed = topic.strip()
    code = _topic_code(trimmed)
    if _CODE_RE.match(code):
        rest = trimmed[len(code) :].strip()
        return rest or trimmed
    return trimmed


def _topic_slug(topic: str) -> str:
    code = _topic_code(topic)
    return code if _CODE_RE.match(code) else quote(topic.strip(), safe="")


def _code_sort_key(code: str, title: str) -> tuple:
    parts: list[tuple[int, int | str]] = []
    for seg in code.split("."):
        if seg.isdigit():
            parts.append((0, int(seg)))
        else:
            parts.append((1, seg))
    return (parts, title)


@router.get("/subjects")
async def list_subjects(db: Db) -> dict:
    rows = await db.get_portal_subjects_raw()
    grouped: dict[int, dict] = {}
    for row in rows:
        no = int(row["subject_no"])
        entry = grouped.setdefault(
            no,
            {
                "subjectNo": no,
                "name": str(row.get("subject") or f"Subject {no}"),
                "section": str(row.get("section") or ""),
                "paper": int(row.get("paper") or 2),
                "topics": 0,
                "short": 0,
                "long": 0,
                "freeCount": 0,
            },
        )
        entry["topics"] += 1
        entry["short"] += int(row.get("short_count") or 0)
        entry["long"] += int(row.get("long_count") or 0)
        entry["freeCount"] += int(row.get("free_count") or 0)
    data = [grouped[k] for k in sorted(grouped)]
    return {"data": data}


@router.get("/subjects/{subject_no}")
async def get_subject(subject_no: int, db: Db) -> dict:
    rows = await db.get_portal_subject_topics_raw(subject_no)
    if not rows:
        raise HTTPException(status_code=404, detail="Subject not found.")

    by_topic: dict[str, dict] = {}
    for row in rows:
        topic = str(row["topic"])
        entry = by_topic.setdefault(
            topic,
            {
                "slug": _topic_slug(topic),
                "code": _topic_code(topic),
                "title": _topic_title(topic),
                "short": 0,
                "long": 0,
                "freeCount": 0,
            },
        )
        entry["short"] += int(row.get("short_count") or 0)
        entry["long"] += int(row.get("long_count") or 0)
        entry["freeCount"] += int(row.get("free_count") or 0)

    topics = sorted(by_topic.values(), key=lambda t: _code_sort_key(t["code"], t["title"]))
    return {
        "data": {
            "subjectNo": subject_no,
            "name": str(rows[0].get("subject") or f"Subject {subject_no}"),
            "section": str(rows[0].get("section") or ""),
            "paper": int(rows[0].get("paper") or 2),
            "topics": topics,
        }
    }


@router.get("/subjects/{subject_no}/topics/{slug:path}")
async def get_topic_questions(subject_no: int, slug: str, db: Db) -> dict:
    if _CODE_RE.match(slug):
        rows = await db.get_portal_topic_answers(subject_no, topic_prefix=slug)
    else:
        rows = await db.get_portal_topic_answers(subject_no, exact_topic=unquote(slug))
    if not rows:
        raise HTTPException(status_code=404, detail="Topic not found.")

    questions = []
    for r in rows:
        qtype = r.get("question_type")
        kind = qtype if qtype in ("short", "long") else "other"
        marks = 5 if kind == "short" else (10 if kind == "long" else None)
        questions.append(
            {
                "id": str(r["id"]),
                "question": str(r.get("question") or "").strip(),
                "answer": str(r["content"]),
                "kind": kind,
                "marks": marks,
                "wordCount": int(r["word_count"]) if r.get("word_count") is not None else None,
                "isFreeSample": bool(r.get("is_free_sample")),
            }
        )

    first = rows[0]
    topic = str(first["topic"])
    return {
        "data": {
            "subjectNo": subject_no,
            "subjectName": str(first.get("subject") or f"Subject {subject_no}"),
            "section": str(first.get("section") or ""),
            "paper": int(first.get("paper") or 2),
            "title": _topic_title(topic),
            "code": _topic_code(topic),
            "questions": questions,
        }
    }
