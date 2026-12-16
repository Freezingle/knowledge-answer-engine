"""Operational endpoints: liveness, readiness and an admin auth check."""

from fastapi import APIRouter, HTTPException, status

from app.api.dependencies import AdminOnly, Db
from app.db.postgres import ping

# Mounted at the application root (not under /api/v1) so probes have stable URLs.
probes = APIRouter(tags=["system"])

# Mounted under /api/v1/admin.
admin = APIRouter(prefix="/admin", tags=["admin"], dependencies=[AdminOnly])


@probes.get("/health")
async def health() -> dict[str, str]:
    """Liveness: the process is running. Deliberately does not touch PostgreSQL."""
    return {"status": "ok"}


@probes.get("/ready")
async def ready(db: Db) -> dict[str, str]:
    """Readiness: PostgreSQL is reachable."""
    if not await ping(db):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        )
    return {"status": "ready"}


@admin.get("/ping")
async def admin_ping() -> dict[str, str]:
    """Succeeds only with a valid X-Admin-Key; used to verify admin access."""
    return {"status": "authenticated"}
