import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _make(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "database_url": "postgresql://user:pass@localhost:5432/loksewa_ai",
        "admin_api_key": "a-sufficiently-long-key",
    }
    return Settings(**{**base, **overrides})


def test_defaults_are_applied():
    s = _make()
    assert s.app_env == "development"
    assert s.postgres_connect_timeout_s == 5.0
    assert s.worker_heartbeat_interval_s == 30.0


def test_admin_key_must_be_long_enough():
    with pytest.raises(ValidationError):
        _make(admin_api_key="short")


def test_required_fields_are_enforced():
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_log_level_is_normalised_and_validated():
    assert _make(log_level="debug").log_level == "DEBUG"
    with pytest.raises(ValidationError):
        _make(log_level="loud")


def test_quota_owner_is_optional_and_blank_means_shared():
    assert _make().worker_quota_owner is None
    assert _make(worker_quota_owner="  ").worker_quota_owner is None
    assert _make(worker_quota_owner=" laptop ").worker_quota_owner == "laptop"


def test_secrets_do_not_leak_in_repr():
    s = _make(admin_api_key="super-secret-admin-key-123")
    assert "super-secret-admin-key-123" not in repr(s)
    assert "localhost:5432" not in repr(s)


def test_settings_read_from_environment(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@env-host:5432/from_env")
    monkeypatch.setenv("ADMIN_API_KEY", "key-from-the-environment-1")
    s = Settings(_env_file=None)
    assert "from_env" in s.database_url.get_secret_value()
    assert s.admin_api_key.get_secret_value() == "key-from-the-environment-1"
