"""Version 1 API router. Feature routers are added here as milestones land."""

from fastapi import APIRouter

from app.api.v1.endpoints import portal, progress, system

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(system.admin)
api_router.include_router(progress.router)
api_router.include_router(portal.router)
