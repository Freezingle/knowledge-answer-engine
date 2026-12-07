"""Parses the Loksewa question-bank PDF into short/long question records.

The PDF mixes three layouts (all supported here):

* ``Short Questions [5 Marks]`` / ``Long Questions [10 Marks]`` with plain ``1.`` numbering
* ``PART I: PROBABLE SHORT QUESTIONS (5 MARKS)`` / ``PART II: ...`` with ``Q1.`` numbering
* ``PART A: SHORT QUESTIONS [5 MARKS]`` / ``PART B: ...`` with ``Q.No. 1.`` numbering

Section D (technical writing / case studies) is intentionally skipped. Parsing is
layout-tolerant: question text is reflowed from wrapped lines, and numbering restarts
inside each topic are handled by tracking the expected next number.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from app.db.schema import QUESTION_TYPE_LONG, QUESTION_TYPE_SHORT

SECTION_RE = re.compile(r"^\s*Section\s+([A-D])\b", re.IGNORECASE)
SUBJECT_HEADING_RE = re.compile(r"^\s*(\d{1,2})\.\s+(\S.*)$")
TOPIC_RE = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})(?:\.(\d{1,2}))?\s+(\S.*)$")
QNO_RE = re.compile(r"^\s*Q\.?\s*No\.?\s*(\d+)\s*[.:]?\s*(.*)$", re.IGNORECASE)
QBARE_RE = re.compile(r"^\s*Q\s*(\d+)\s*[.:]?\s*(.*)$", re.IGNORECASE)
PLAIN_RE = re.compile(r"^\s*(\d{1,3})\.\s+(\S.*)$")
PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,3}\s*$")

SHORT_HEADER_RE = re.compile(
    r"(short\s+questions|short\s+answer\s+questions|probable\s+short)",
    re.IGNORECASE,
)
LONG_HEADER_RE = re.compile(
    r"(long\s+questions|long\s+answer\s+questions|probable\s+long)",
    re.IGNORECASE,
)

# A subject heading is a title, never a question. This blocks long questions that
# happen to sit right before a mode header from being mistaken for headings.
QUESTION_OPENERS = (
    "explain",
    "define",
    "what",
    "why",
    "how",
    "discuss",
    "differentiate",
    "describe",
    "compare",
    "state",
    "list",
    "write",
    "derive",
    "calculate",
    "illustrate",
    "design",
    "draw",
    "give",
    "mention",
    "briefly",
    "elaborate",
    "justify",
    "identify",
)

SUBJECT_NAMES: dict[int, str] = {
    1: "Computer Networks",
    2: "Computer Architecture & Organization and Microprocessors",
    3: "Digital Design",
    4: "Basic Electrical & Electronics",
    5: "Principles of Electronic Communications",
    6: "Structured and Object Oriented Programming",
    7: "Data Structures",
    8: "Software Engineering",
    9: "Database Management System",
    10: "Operating System",
    11: "Artificial Intelligence",
    12: "Theory of Computation",
    13: "Compiler Design",
    14: "Computer Graphics",
    15: "Recent Trends in Computing",
}


@dataclass
class ParsedQuestion:
    section: str
    subject_no: int
    subject: str
    topic: str
    question_type: str
    marks: int
    number: int
    text: str

    @property
    def question_key(self) -> str:
        """Stable identity across re-parses and re-seeds."""
        parts = [
            self.section,
            str(self.subject_no),
            _normalise(self.topic),
            self.question_type,
            str(self.number),
            _normalise(self.text),
        ]
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


@dataclass
class ParseResult:
    questions: list[ParsedQuestion] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        short = sum(1 for q in self.questions if q.question_type == QUESTION_TYPE_SHORT)
        long = sum(1 for q in self.questions if q.question_type == QUESTION_TYPE_LONG)
        return {"short": short, "long": long, "total": len(self.questions)}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_mode_header(line: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    # A header line is short and starts the block; question text can also mention
    # "short questions", so require a standalone-ish marker.
    if len(stripped) > 90:
        return None
    if re.match(r"^PART\b", stripped, re.IGNORECASE) or re.match(
        r"^(Short|Long)\s+(Questions|Answer\s+Questions)\b", stripped, re.IGNORECASE
    ):
        if SHORT_HEADER_RE.search(stripped):
            return QUESTION_TYPE_SHORT
        if LONG_HEADER_RE.search(stripped):
            return QUESTION_TYPE_LONG
    return None


def _next_meaningful(lines: list[str], start: int) -> str:
    for line in lines[start + 1 : start + 4]:
        if line.strip():
            return line.strip()
    return ""


def _looks_like_subject_heading(
    lines: list[str], index: int, current_subject: int
) -> re.Match[str] | None:
    """Subject headings are ``N. Title`` and are followed by a mode/topic heading."""
    match = SUBJECT_HEADING_RE.match(lines[index])
    if not match:
        return None
    number = int(match.group(1))
    if number != current_subject + 1:
        return None
    title = match.group(2).strip()
    if len(title) > 100 or title.endswith("?"):
        return None
    if title.split()[0].rstrip(",").lower() in QUESTION_OPENERS:
        return None
    nxt = _next_meaningful(lines, index)
    if not nxt:
        return None
    if _is_mode_header(nxt) or TOPIC_RE.match(nxt) or SECTION_RE.match(nxt):
        return match
    # "2. Computer Architecture & Organization and" wraps onto the next line, which is
    # then followed by the mode header.
    if title.endswith("and") or title.endswith(","):
        after = ""
        count = 0
        for line in lines[index + 1 :]:
            if not line.strip():
                continue
            count += 1
            if count == 2:
                after = line.strip()
                break
        if _is_mode_header(after) or TOPIC_RE.match(after):
            return match
    return None


def _should_stop(line: str) -> bool:
    return bool(re.match(r"^\s*Section\s+D\b", line, re.IGNORECASE)) or bool(
        re.match(r"^\s*Part\s+1:\s*Technical\s+Writing", line, re.IGNORECASE)
    )


def _start_question(line: str, mode: str, expected: int) -> tuple[int, str] | None:
    """Return ``(number, text)`` if this line starts a question in ``mode``."""
    match = QNO_RE.match(line) or QBARE_RE.match(line)
    if match:
        return int(match.group(1)), match.group(2).strip()

    match = PLAIN_RE.match(line)
    if not match:
        return None
    number = int(match.group(1))
    text = match.group(2).strip()
    # Topic headings look like ``1.2 Link Layer`` and never match this pattern, but
    # numbered lists inside prose do. Only accept sequential numbering or a restart.
    if number != expected and number != 1:
        return None
    if len(text) < 8:
        return None
    return number, text


def parse_question_bank(text: str) -> ParseResult:
    lines = text.replace("\f", "\n").splitlines()
    result = ParseResult()

    section = "A"
    subject_no = 0
    subject = ""
    topic = ""
    mode: str | None = None
    expected = 1
    current: ParsedQuestion | None = None

    def flush() -> None:
        nonlocal current
        if current is not None:
            current.text = _normalise(current.text)
            if len(current.text) >= 8:
                result.questions.append(current)
            current = None

    index = 0
    while index < len(lines):
        raw = lines[index]
        line = raw.strip()

        if _should_stop(raw):
            break
        if not line or PAGE_NUMBER_RE.match(line):
            index += 1
            continue

        section_match = SECTION_RE.match(line)
        if section_match:
            flush()
            section = section_match.group(1).upper()
            mode = None
            topic = ""
            index += 1
            continue

        detected_mode = _is_mode_header(line)
        if detected_mode:
            flush()
            mode = detected_mode
            expected = 1
            index += 1
            continue

        subject_match = _looks_like_subject_heading(lines, index, subject_no)
        if subject_match:
            flush()
            subject_no = int(subject_match.group(1))
            subject = _normalise(subject_match.group(2))
            # Wrapped heading: merge one continuation line if the title is incomplete.
            if subject.endswith(("and", ",")):
                continuation = _next_meaningful(lines, index)
                if continuation and not _is_mode_header(continuation):
                    subject = _normalise(f"{subject} {continuation}")
            subject = SUBJECT_NAMES.get(subject_no, subject)
            topic = ""
            mode = None
            index += 1
            continue

        topic_match = TOPIC_RE.match(line)
        if topic_match:
            flush()
            # Subjects 6-15 have no standalone heading in the PDF; the topic prefix
            # (``8.2``) is the only place the subject number appears.
            subject_no = int(topic_match.group(1))
            subject = SUBJECT_NAMES.get(subject_no, subject or f"Subject {subject_no}")
            heading = f"{topic_match.group(1)}.{topic_match.group(2)}"
            title = topic_match.group(4).strip()
            # Topic headings wrap in the source (e.g. ending with a comma).
            lookahead = index
            while title.endswith(",") and lookahead + 1 < len(lines):
                lookahead += 1
                nxt = lines[lookahead].strip()
                if not nxt or _is_mode_header(nxt) or TOPIC_RE.match(nxt):
                    break
                title = f"{title} {nxt}"
            topic = _normalise(f"{heading} {title}")
            expected = 1
            index = lookahead + 1
            continue

        if mode is not None:
            # Numbered items inside a question ("Q29. Compare: 1. Binary Search Tree.")
            # are part of that question, not separate questions.
            if (
                current is not None
                and current.text.rstrip().endswith(":")
                and PLAIN_RE.match(line)
                and not QNO_RE.match(line)
                and not QBARE_RE.match(line)
            ):
                current.text = f"{current.text} {line}"
                index += 1
                continue

            started = _start_question(line, mode, expected)
            if started is not None:
                number, question_text = started
                flush()
                current = ParsedQuestion(
                    section=section,
                    subject_no=subject_no,
                    subject=subject or SUBJECT_NAMES.get(subject_no, f"Subject {subject_no}"),
                    topic=topic,
                    question_type=mode,
                    marks=5 if mode == QUESTION_TYPE_SHORT else 10,
                    number=number,
                    text=question_text,
                )
                expected = number + 1
                index += 1
                continue

            if current is not None:
                current.text = f"{current.text} {line}"
            index += 1
            continue

        index += 1

    flush()
    if not result.questions:
        result.warnings.append("No questions parsed; check the PDF and Section headers.")
    unknown = {q.subject_no for q in result.questions if q.subject_no not in SUBJECT_NAMES}
    if unknown:
        result.warnings.append(f"Unknown subject numbers: {sorted(unknown)}")
    return result


def extract_text_from_pdf(path: str) -> str:
    """Extract text page by page, preferring layout mode when pypdf supports it."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    chunks: list[str] = []
    for page in reader.pages:
        try:
            chunks.append(page.extract_text(extraction_mode="layout") or "")
        except TypeError:  # older pypdf without layout mode
            chunks.append(page.extract_text() or "")
    return "\n\f\n".join(chunks)
