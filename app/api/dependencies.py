"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.core.security import require_admin
from app.db.postgres import Database


def get_db(request: Request) -> Database:
    """The application's database handle, created once in the lifespan."""
    return request.app.state.db


Db = Annotated[Database, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
AdminOnly = Depends(require_admin)
