"""Prompt loading, versioning and rendering.

The master prompts live in files so they can be edited without a code change. The
SHA-256 of the content is stored on every answer, so a regenerated answer can always
be traced back to the exact prompt that produced it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

QUESTION_PLACEHOLDER = "{{question}}"
SUBJECT_PLACEHOLDER = "{{subject}}"
TOPIC_PLACEHOLDER = "{{topic}}"


@dataclass(frozen=True)
class PromptTemplate:
    path: str
    text: str
    version: str

    def render(self, *, question: str, subject: str, topic: str) -> str:
        # Plain token replacement, never str.format: master prompts may contain braces.
        return (
            self.text.replace(QUESTION_PLACEHOLDER, question)
            .replace(SUBJECT_PLACEHOLDER, subject)
            .replace(TOPIC_PLACEHOLDER, topic)
        )


class PromptStore:
    """Loads and caches prompt templates by path."""

    def __init__(self) -> None:
        self._cache: dict[str, PromptTemplate] = {}

    def load(self, path: str) -> PromptTemplate:
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        text = Path(path).read_text(encoding="utf-8")
        if QUESTION_PLACEHOLDER not in text:
            raise ValueError(f"Prompt {path} must contain {QUESTION_PLACEHOLDER}")
        version = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        template = PromptTemplate(path=path, text=text, version=version)
        self._cache[path] = template
        return template
