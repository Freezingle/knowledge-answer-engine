"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings, get_settings
from app.core.security import require_admin


def get_db(request: Request) -> AsyncDatabase:
    """The application's database handle, created once in the lifespan."""
    return request.app.state.db


Db = Annotated[AsyncDatabase, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
AdminOnly = Depends(require_admin)
