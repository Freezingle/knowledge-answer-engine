"""Application settings, loaded from environment variables (and an optional .env file)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_ADMIN_KEY_LENGTH = 16


class Settings(BaseSettings):
    """Typed, validated configuration shared by the API and the worker."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    expose_api_docs: bool = True

    database_url: SecretStr
    postgres_connect_timeout_s: float = Field(default=5.0, gt=0)
    postgres_pool_min_size: int = Field(default=1, ge=1)
    postgres_pool_max_size: int = Field(default=10, ge=1)

    admin_api_key: SecretStr

    worker_id: str | None = None
    worker_heartbeat_interval_s: float = Field(default=30.0, gt=0)

    # --- Answer generation (Gemini) ------------------------------------------------
    # One API key, quotas enforced per model and therefore per question category.
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    # Short answers use the cheaper/faster Flash lane, long answers the stronger one.
    gemini_model_short: str = "gemini-3.5-flash"
    # 3.8 Flash was persistently 503 (high demand); 3.6 Flash is available and has
    # its own daily quota, so the two lanes still do not share a 20/day allowance.
    gemini_model_long: str = "gemini-3.6-flash"
    gemini_temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    gemini_timeout_s: float = Field(default=180.0, gt=0)
    gemini_short_max_output_tokens: int = Field(default=2048, ge=128)
    gemini_long_max_output_tokens: int = Field(default=8192, ge=128)
    # Gemini 3 models think by default, and thinking tokens count against
    # maxOutputTokens; with the default (medium) a 5-mark answer was truncated at 33
    # words. 3.5 and 3.6 Flash support "minimal", which keeps the whole output budget
    # for the answer. If you switch the long lane back to 3.8 Flash, use "low" there
    # (3.8 does not support minimal). Never use thinkingBudget on Gemini 3.x.
    gemini_short_thinking_level: Literal["minimal", "low", "medium", "high"] = "minimal"
    gemini_long_thinking_level: Literal["minimal", "low", "medium", "high"] = "minimal"

    # Per-category limits. Defaults match the Gemini free tier for Flash models
    # (5 RPM / 20 RPD), which answers the short bank in ~89 days. Raise these for
    # Tier 1 (up to 1,000 RPM / 10,000 RPD) to finish in hours.
    short_requests_per_minute: int = Field(default=5, ge=1)
    short_requests_per_day: int = Field(default=20, ge=1)
    short_concurrency: int = Field(default=1, ge=1)
    short_batch_size: int = Field(default=1, ge=1, le=20)
    long_requests_per_minute: int = Field(default=5, ge=1)
    long_requests_per_day: int = Field(default=20, ge=1)
    long_concurrency: int = Field(default=1, ge=1)
    long_batch_size: int = Field(default=1, ge=1, le=10)
    worker_requests_per_hour: int = Field(default=5, ge=0)
    worker_rate_limit_base_s: float = Field(default=300.0, ge=5.0)
    worker_rate_limit_max_s: float = Field(default=1800.0, ge=30.0)
    agy_bin_path: str = "/home/dpx/.local/bin/agy"
    agy_profile_home: str | None = None
    cloudflare_api_token: SecretStr | None = None
    cloudflare_zone_id: str | None = None
    cloudflare_analytics_host: str = "loksewa.dipesh-acharya.com.np"

    # The whole bank must be answered within this many days from the first run.
    # 90 leaves room for an 89-day free-tier plan (1,768 short at 20 requests/day).
    answer_deadline_days: int = Field(default=90, ge=1)

    # Master prompts (markdown/text) with {{question}}, {{subject}} and {{topic}}
    # placeholders. Versioned by content hash, so edits are traceable in answers.
    short_prompt_path: str = "app/prompts/short_answer.txt"
    long_prompt_path: str = "app/prompts/long_answer.txt"
    # Section D questions are queued as ``long`` and pick their prompt by topic (or,
    # for case studies, by subject). An unmatched question uses LONG_PROMPT_PATH.
    technical_proposal_prompt_path: str = "app/prompts/technical_proposal_answer.txt"
    technical_essay_prompt_path: str = "app/prompts/essay_answers.txt"
    technical_views_prompt_path: str = "app/prompts/views_and_criticism.txt"
    case_study_prompt_path: str = "app/prompts/case_study.txt"

    # --- Queue behaviour -----------------------------------------------------------
    worker_poll_interval_s: float = Field(default=5.0, gt=0)
    worker_job_lease_s: int = Field(default=600, ge=60)
    worker_max_attempts: int = Field(default=3, ge=1)
    worker_retry_base_s: float = Field(default=30.0, gt=0)
    # A timed-out request may already have been counted upstream, so the job is put
    # back with this cooldown instead of being retried within seconds.
    worker_timeout_cooldown_s: float = Field(default=900.0, gt=0)
    # Which end of the queue this worker takes jobs from. Safe with a shared PostgreSQL
    # database in either direction: a claim uses FOR UPDATE SKIP LOCKED, so two workers
    # never answer the same question. Set it to "reverse" on the second machine to work
    # the bank from the last chapter upward while the first works down from the first.
    worker_claim_direction: Literal["forward", "reverse"] = "forward"
    # Whose daily quota budget this worker spends. Unset keeps one shared budget per
    # category, correct for a single API key. Give each machine a distinct name when
    # they use different keys/projects: the request counter and the "answered today"
    # count are then per owner, so the second key gets its own full daily allowance
    # instead of draining the first one's.
    worker_quota_owner: str | None = None

    @field_validator("worker_quota_owner")
    @classmethod
    def _blank_owner_means_shared_budget(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    @field_validator("admin_api_key")
    @classmethod
    def _admin_key_must_be_long_enough(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < MIN_ADMIN_KEY_LENGTH:
            raise ValueError(f"ADMIN_API_KEY must be at least {MIN_ADMIN_KEY_LENGTH} characters")
        return value

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Unsupported LOG_LEVEL: {value}")
        return level


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()  # type: ignore[call-arg]  # required fields come from the environment
