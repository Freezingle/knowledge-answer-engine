"""Answer one Section D question per style, exactly as the worker would.

Usage::

    python -m app.worker.sample_section_d --dry-run   # render prompts only, no API calls
    python -m app.worker.sample_section_d             # writes sample_section_d.txt

Section D questions are queued as ``long`` like any other long answer; only the prompt
differs, chosen by topic (or subject) exactly as the worker chooses it:

* "Technical Proposal-Based Questions" -> technical_proposal_answer.txt
* "Essay-Based Questions"              -> essay_answers.txt
* "Views and Criticism-Based Question" -> views_and_criticism.txt
* subject "Case Study"                 -> case_study.txt

Questions come from the Section D part of the question-bank PDF (or ``--text``).
Prompt selection goes through ``CategoryLimits.prompt_path_for`` and generation through
the same Gemini settings the worker uses, so the report is a faithful dry run. No
MongoDB connection is made.
"""

from __future__ import annotations

import argparse
import asyncio
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from app.core.config import Settings, get_settings
from app.db.schema import QUESTION_TYPE_LONG
from app.ingestion.parser import ParsedQuestion, extract_text_from_pdf
from app.worker.gemini import GeminiClient, RetryableGeminiError, TimeoutGeminiError
from app.worker.prompts import PromptStore
from app.worker.sample import DEFAULT_PDF, _build_documents, _json
from app.worker.scheduler import category_limits

DEFAULT_OUT = "sample_section_d.txt"

SUBJECT_NO_TECHNICAL = 16
SUBJECT_NO_CASE_STUDY = 17
SUBJECT_TECHNICAL = "Technical Writing"
SUBJECT_CASE_STUDY = "Case Study"

# (lane start marker, next-section marker-ish, starts a case-study part)
PART_STARTS = (
    (re.compile(r"^A\.\s*Probable\s+Technical\s+Writing", re.IGNORECASE | re.MULTILINE), False),
    (re.compile(r"^A\.\s*Probable\s+Case\s+Study", re.IGNORECASE | re.MULTILINE), True),
)
STOP_RE = re.compile(r"^B\.\s+\S", re.MULTILINE)
TOPIC_RE = re.compile(r"^(\d+)\.\s+([A-Z][^\n]{2,70})$", re.MULTILINE)
QNO_RE = re.compile(r"Q\.No\.\s*(\d+)\.\s*", re.IGNORECASE)


def _normalise(text: str) -> str:
    # The PDF wraps hyphenated words across lines ("e- Governance"); rejoin them.
    text = re.sub(r"(?<=[A-Za-z])- +(?=[A-Za-z])", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_section_d(text: str) -> list[ParsedQuestion]:
    """Pull Section D questions out of the raw question-bank text."""
    questions: list[ParsedQuestion] = []
    for start_re, case_study in PART_STARTS:
        starts = [m for m in start_re.finditer(text)]
        if not starts:
            continue
        begin = starts[-1].end()
        stop = STOP_RE.search(text, begin)
        block = text[begin : stop.start() if stop else len(text)]

        # Topic headers and question starts, in document order.
        events: list[tuple[int, str, object]] = []
        for m in TOPIC_RE.finditer(block):
            # A topic header is followed by its questions, never by prose about marks.
            nxt = block[m.end() : m.end() + 12]
            if not nxt.lstrip().startswith("Q.No."):
                continue
            events.append((m.start(), "topic", m.group(2).strip()))
        for m in QNO_RE.finditer(block):
            events.append((m.start(), "question", m))
        events.sort(key=lambda item: item[0])

        topic = ""
        for position, kind, payload in events:
            if kind == "topic":
                topic = str(payload)
                continue
            number = int(payload.group(1))  # type: ignore[union-attr]
            next_position = next(
                (p for p, _, _ in events if p > position), len(block)
            )
            body = _normalise(block[payload.end() : next_position])  # type: ignore[union-attr]
            if not body:
                continue
            questions.append(
                ParsedQuestion(
                    section="D",
                    subject_no=SUBJECT_NO_CASE_STUDY if case_study else SUBJECT_NO_TECHNICAL,
                    subject=SUBJECT_CASE_STUDY if case_study else SUBJECT_TECHNICAL,
                    topic=topic or ("Case Study" if case_study else "Technical Writing"),
                    question_type=QUESTION_TYPE_LONG,
                    marks=20 if case_study else 10,
                    number=number,
                    text=body,
                )
            )
    return questions


def _one_per_style(questions: list[ParsedQuestion]) -> list[ParsedQuestion]:
    """First question of each style, so every Section D prompt is exercised once."""
    wanted = (
        "technical proposal",
        "essay",
        "views and criticism",
        "case study",
    )
    picked: list[ParsedQuestion] = []
    for keyword in wanted:
        match = next(
            (
                q
                for q in questions
                if keyword in f"{q.topic} {q.subject}".casefold()
            ),
            None,
        )
        if match is not None:
            picked.append(match)
    return picked


async def _generate(
    gemini: GeminiClient, limits, prompt: str, settings: Settings, retries: int
) -> tuple[object | None, str | None]:
    """Same retry policy as the worker: back off on 5xx/timeouts, give up after retries."""
    for attempt in range(1, retries + 1):
        try:
            result = await gemini.generate(
                model=limits.model,
                prompt=prompt,
                max_output_tokens=limits.max_output_tokens,
                temperature=settings.gemini_temperature,
                thinking_level=limits.thinking_level,
            )
            return result, None
        except TimeoutGeminiError as exc:
            return None, f"{type(exc).__name__}: {exc} (not retried to save quota)"
        except RetryableGeminiError as exc:
            if attempt >= retries:
                return None, f"{type(exc).__name__}: {exc} (after {attempt} attempts)"
            await asyncio.sleep(5 * attempt)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
    return None, "exhausted retries"


async def _answer(
    question: ParsedQuestion,
    settings: Settings,
    gemini: GeminiClient | None,
    worker_id: str,
    retries: int = 3,
) -> list[str]:
    limits = category_limits(settings)[question.question_type]
    prompt_path = limits.prompt_path_for(
        question.topic, question.subject, question.section
    )
    template = PromptStore().load(prompt_path)
    prompt = template.render(
        question=question.text, subject=question.subject, topic=question.topic
    )

    lines = [
        "=" * 78,
        f"{question.question_type.upper()} | {question.subject} | {question.topic} "
        f"| Q.No. {question.number}",
        "=" * 78,
        f"marks: {question.marks}",
        f"model: {limits.model}  (thinking={limits.thinking_level}, "
        f"max_output_tokens={limits.max_output_tokens})",
        f"prompt: {prompt_path}  (version {template.version})",
        f"question_key: {question.question_key}",
        "",
        "--- question ---",
        question.text,
        "",
        "--- rendered prompt ---",
        prompt,
        "",
    ]

    if gemini is None:
        lines.extend(["[dry run: no API request sent]", ""])
        return lines

    started_at = datetime.now(UTC)
    result, error = await _generate(gemini, limits, prompt, settings, retries)
    if result is None:
        lines.extend(
            [
                "--- GENERATION FAILED (the worker would requeue this job) ---",
                str(error),
                "",
            ]
        )
        return lines
    finished_at = datetime.now(UTC)
    duration_ms = round((finished_at - started_at).total_seconds() * 1000, 1)

    lines.extend(["--- answer (readable) ---", result.text, ""])
    documents = _build_documents(
        question=question,
        answer_text=result.text,
        model=result.model,
        prompt_version=template.version,
        prompt_tokens=result.usage.prompt_tokens,
        candidate_tokens=result.usage.candidate_tokens,
        thoughts_tokens=result.usage.thoughts_tokens,
        total_tokens=result.usage.total_tokens,
        finish_reason=result.finish_reason,
        duration_ms=duration_ms,
        started_at=started_at,
        finished_at=finished_at,
        settings=settings,
        worker_id=worker_id,
    )
    lines.append("--- documents that WOULD be stored ---")
    lines.append(f"[answers] {_json(documents['answers'])}")
    lines.append(f"[jobs] {_json(documents['jobs'])}")
    lines.append("")
    lines.append(
        f"finish_reason={result.finish_reason}  words={len(result.text.split())}  "
        f"chars={len(result.text)}  duration_ms={duration_ms}  "
        f"tokens(prompt={result.usage.prompt_tokens}, "
        f"candidate={result.usage.candidate_tokens}, "
        f"thoughts={result.usage.thoughts_tokens}, total={result.usage.total_tokens})"
    )
    lines.append("")
    return lines


async def _main(args: argparse.Namespace) -> int:
    settings = get_settings()

    if args.text:
        text = await asyncio.to_thread(Path(args.text).read_text, encoding="utf-8")
    else:
        text = await asyncio.to_thread(extract_text_from_pdf, args.pdf)

    questions = parse_section_d(text)
    if not questions:
        print("ERROR: no Section D questions found in the source")
        return 2

    selected = _one_per_style(questions)[: args.limit]
    limits = category_limits(settings)
    long_lane = limits[QUESTION_TYPE_LONG]
    counts: dict[str, int] = {}
    for question in questions:
        style = long_lane.prompt_path_for(
            question.topic, question.subject, question.section
        )
        counts[style] = counts.get(style, 0) + 1

    gemini = None
    if not args.dry_run:
        if settings.gemini_api_key is None:
            print("ERROR: GEMINI_API_KEY is not set in the environment/.env")
            return 2
        host = urlsplit(settings.gemini_base_url).hostname or "gemini"
        gemini = GeminiClient(
            settings.gemini_api_key.get_secret_value(),
            base_url=settings.gemini_base_url,
            timeout_s=args.timeout or settings.gemini_timeout_s,
        )
        worker_id = f"{host}-section-d-{datetime.now(UTC):%H%M%S}"
    else:
        worker_id = "dry-run"

    lines = [
        "=" * 78,
        "LOKSEWA AI - SECTION D SAMPLE (WORKER SIMULATION, NO MONGODB WRITES)",
        "=" * 78,
        f"mode: {'DRY RUN (prompts only)' if args.dry_run else 'LIVE (real API calls)'}",
        f"generated_at: {datetime.now(UTC).isoformat()}",
        f"section D questions parsed: {counts} (total {len(questions)})",
        f"temperature: {settings.gemini_temperature}",
        "lanes:",
        *(
            f"  {category}: model={lane.model} rpm={lane.requests_per_minute} "
            f"rpd={lane.requests_per_day} prompt={lane.prompt_path}"
            for category, lane in limits.items()
        ),
        f"answering: {len(selected)} question(s)",
        "",
    ]

    try:
        for question in selected:
            lines.extend(await _answer(question, settings, gemini, worker_id, retries=args.retries))
    finally:
        if gemini is not None:
            await gemini.aclose()

    lines.extend(["=" * 78, "END OF SECTION D SAMPLE", "=" * 78])
    report = "\n".join(lines) + "\n"
    await asyncio.to_thread(Path(args.out).write_text, report, encoding="utf-8")
    print(f"Wrote {args.out} ({len(report)} chars, {len(selected)} question(s))")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="Question-bank PDF")
    parser.add_argument("--text", default=None, help="Use a pre-extracted text dump instead")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Report file to write")
    parser.add_argument("--limit", type=int, default=4, help="How many samples to answer")
    parser.add_argument("--retries", type=int, default=3, help="Retries for 5xx/timeout")
    parser.add_argument("--timeout", type=float, default=None, help="Per-request timeout")
    parser.add_argument(
        "--dry-run", action="store_true", help="Render prompts without calling the API"
    )
    raise SystemExit(asyncio.run(_main(parser.parse_args())))


if __name__ == "__main__":
    main()
