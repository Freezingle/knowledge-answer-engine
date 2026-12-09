import httpx
import pytest

from app.worker.gemini import (
    ConfigurationError,
    FatalGeminiError,
    GeminiClient,
    RateLimitedError,
    RetryableGeminiError,
    TimeoutGeminiError,
)


def _client(handler) -> GeminiClient:
    return GeminiClient(
        "test-key",
        base_url="https://gemini.test/v1beta",
        timeout_s=5,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _request_body(request: httpx.Request) -> dict:
    import json

    return json.loads(request.content)


async def test_successful_generation_parses_text_and_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        body = _request_body(request)
        assert body["generationConfig"]["maxOutputTokens"] == 512
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Answer text"}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 20,
                    "thoughtsTokenCount": 5,
                    "totalTokenCount": 30,
                },
            },
        )

    result = await _client(handler).generate(
        model="gemini-test",
        prompt="hi",
        max_output_tokens=512,
        temperature=0.4,
        thinking_level="minimal",
    )

    assert result.text == "Answer text"
    assert result.finish_reason == "STOP"
    assert result.usage.thoughts_tokens == 5
    assert result.usage.total_tokens == 30


async def test_429_becomes_rate_limited_with_retry_after():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "17"}, json={"error": {}})

    with pytest.raises(RateLimitedError) as raised:
        await _client(handler).generate(
            model="gemini-test", prompt="hi", max_output_tokens=512, temperature=0.4
        )

    assert raised.value.retry_after_s == 17


async def test_timeout_is_classified_separately_from_other_retryable_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(TimeoutGeminiError):
        await _client(handler).generate(
            model="gemini-test", prompt="hi", max_output_tokens=512, temperature=0.4
        )

    # The queue still treats it as retryable, but with a long cooldown.
    assert issubclass(TimeoutGeminiError, RetryableGeminiError)


async def test_5xx_is_retryable_and_malformed_request_is_fatal():
    retryable = _client(lambda _: httpx.Response(503, json={"error": {}}))
    fatal = _client(lambda _: httpx.Response(400, json={"error": {"message": "bad arg"}}))

    with pytest.raises(RetryableGeminiError):
        await retryable.generate(
            model="gemini-test", prompt="hi", max_output_tokens=512, temperature=0.4
        )
    with pytest.raises(FatalGeminiError, match="bad arg"):
        await fatal.generate(
            model="gemini-test", prompt="hi", max_output_tokens=512, temperature=0.4
        )


async def test_auth_and_model_errors_block_the_lane_instead_of_failing_jobs():
    for status in (401, 403, 404):
        unavailable = _client(
            lambda _, status=status: httpx.Response(
                status, json={"error": {"message": "model not found"}}
            )
        )
        with pytest.raises(ConfigurationError, match="model not found"):
            await unavailable.generate(
                model="wrong-model", prompt="hi", max_output_tokens=512, temperature=0.4
            )


async def test_safety_block_is_fatal():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": []}, "finishReason": "SAFETY"},
                ]
            },
        )

    with pytest.raises(FatalGeminiError, match="blocked"):
        await _client(handler).generate(
            model="gemini-test", prompt="hi", max_output_tokens=512, temperature=0.4
        )
