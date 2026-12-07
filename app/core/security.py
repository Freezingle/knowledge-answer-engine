"""Admin authentication: a shared secret sent in the X-Admin-Key header."""

import hmac
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings, get_settings

_admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


def verify_admin_key(provided: str | None, expected: str) -> bool:
    """Constant-time comparison so response timing doesn't leak the key."""
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def require_admin(
    provided: Annotated[str | None, Depends(_admin_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """FastAPI dependency: reject the request unless a valid admin key is supplied."""
    if not verify_admin_key(provided, settings.admin_api_key.get_secret_value()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
