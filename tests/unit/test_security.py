from app.core.security import verify_admin_key


def test_matching_key_is_accepted():
    assert verify_admin_key("secret-key-value-1", "secret-key-value-1") is True


def test_wrong_key_is_rejected():
    assert verify_admin_key("secret-key-value-2", "secret-key-value-1") is False


def test_missing_or_empty_key_is_rejected():
    assert verify_admin_key(None, "secret-key-value-1") is False
    assert verify_admin_key("", "secret-key-value-1") is False


def test_non_ascii_key_does_not_crash():
    assert verify_admin_key("clé-секрет", "secret-key-value-1") is False
