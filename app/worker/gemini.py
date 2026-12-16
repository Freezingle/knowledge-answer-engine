"""Minimal async Gemini REST client.

Uses the REST API directly (httpx is already a dependency) so the worker controls
timeouts, retries and quota accounting. Errors are classified for the queue:

* ``RateLimitedError`` - provider quota exhausted; wait and retry the same job.
* ``TimeoutGeminiError`` - the request may have reached the provider, so retrying it
  immediately burns quota; the queue re-schedules it with a long cooldown.
* ``RetryableGeminiError`` - transient network/5xx problem; retry with backoff.
* ``FatalGeminiError`` - bad key/model/request or a safety block; do not retry.

Never log the API key or full request bodies.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

logger = logging.getLogger(__name__)


class GeminiError(Exception):
    """Base class for provider failures."""


class RateLimitedError(GeminiError):
    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class RetryableGeminiError(GeminiError):
    pass


class TimeoutGeminiError(RetryableGeminiError):
    """A slow request that may already have consumed quota upstream."""

    pass


class FatalGeminiError(GeminiError):
    pass


class ConfigurationError(FatalGeminiError):
    """Bad key, permission, or model name: affects every request until fixed."""


@dataclass
class Usage:
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_response(cls, metadata: dict | None) -> Usage:
        metadata = metadata or {}
        return cls(
            prompt_tokens=int(metadata.get("promptTokenCount", 0) or 0),
            candidate_tokens=int(metadata.get("candidatesTokenCount", 0) or 0),
            thoughts_tokens=int(metadata.get("thoughtsTokenCount", 0) or 0),
            total_tokens=int(metadata.get("totalTokenCount", 0) or 0),
        )


@dataclass
class GenerationResult:
    text: str
    model: str
    finish_reason: str | None = None
    usage: Usage = field(default_factory=Usage)


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:  # HTTP-date form
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str,
        timeout_s: float,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s),
            headers={"x-goog-api-key": api_key, "content-type": "application/json"},
        )
        self._owns_client = client is None

    async def generate(
        self,
        *,
        model: str,
        prompt: str,
        max_output_tokens: int,
        temperature: float,
        thinking_level: str | None = None,
        system_instruction: str | None = None,
        response_mime_type: str | None = None,
        response_schema: dict | None = None,
    ) -> GenerationResult:
        generation_config: dict = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if thinking_level:
            # Gemini 3+ uses thinkingLevel; thinkingBudget is deprecated for these
            # models and can intermittently return 400 INVALID_ARGUMENT.
            generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}
        if response_mime_type:
            generation_config["responseMimeType"] = response_mime_type
        if response_schema:
            generation_config["responseSchema"] = response_schema
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        url = f"{self._base_url}/models/{model}:generateContent"
        try:
            response = await self._client.post(url, json=body)
        except httpx.TimeoutException as exc:
            raise TimeoutGeminiError(f"Gemini request timed out: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:
            raise RetryableGeminiError(f"Gemini transport error: {type(exc).__name__}") from exc

        if response.status_code == 429:
            raise RateLimitedError(
                "Gemini rate limit hit",
                retry_after_s=_retry_after_seconds(response.headers.get("retry-after")),
            )
        if response.status_code >= 500:
            raise RetryableGeminiError(f"Gemini server error {response.status_code}")
        if response.status_code in {401, 403, 404}:
            message = _safe_error_message(response)
            raise ConfigurationError(
                f"Gemini configuration problem ({response.status_code}): {message}. "
                "Check GEMINI_API_KEY and the model name; the lane will keep retrying."
            )
        if response.status_code >= 400:
            message = _safe_error_message(response)
            raise FatalGeminiError(
                f"Gemini rejected the request ({response.status_code}): {message}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise RetryableGeminiError("Gemini returned malformed JSON") from exc

        candidates = payload.get("candidates") or []
        if not candidates:
            block = (payload.get("promptFeedback") or {}).get("blockReason")
            raise FatalGeminiError(f"Gemini returned no candidates (blockReason={block})")

        candidate = candidates[0]
        finish_reason = candidate.get("finishReason")
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "\n".join(part.get("text", "") for part in parts).strip()
        if not text:
            if finish_reason in {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT"}:
                raise FatalGeminiError(f"Gemini blocked the answer (finishReason={finish_reason})")
            raise RetryableGeminiError(f"Gemini returned empty text (finishReason={finish_reason})")

        return GenerationResult(
            text=text,
            model=model,
            finish_reason=finish_reason,
            usage=Usage.from_response(payload.get("usageMetadata")),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _safe_error_message(response: httpx.Response) -> str:
    """Extract a short provider message without leaking credentials."""
    try:
        error = response.json().get("error") or {}
        return str(error.get("message", ""))[:300]
    except (ValueError, AttributeError):
        return response.text[:200]
