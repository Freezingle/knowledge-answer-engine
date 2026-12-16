"""Logging setup shared by the API and the worker."""

import logging
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

# Nepal time (UTC+05:45) is the operator's wall clock: logs are read locally, so both
# the ``asctime`` prefix and any scheduled time inside a message are rendered in NPT.
# Stored timestamps stay UTC; only the log output is converted.
NPT = ZoneInfo("Asia/Kathmandu")

_LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S NPT"


def format_npt(moment: datetime) -> str:
    """Render an aware datetime as an NPT wall-clock time for log messages."""
    return moment.astimezone(NPT).strftime("%Y-%m-%d %H:%M NPT")


class _NptFormatter(logging.Formatter):
    """Formatter whose ``asctime`` is Nepal time rather than the host's zone."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        return datetime.fromtimestamp(record.created, tz=NPT).strftime(datefmt or _LOG_DATE_FORMAT)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once; safe to call repeatedly."""
    root = logging.getLogger()
    root.setLevel(level)

    if not any(getattr(h, "_loksewa", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_NptFormatter(_LOG_FORMAT))
        handler._loksewa = True  # type: ignore[attr-defined]
        root.addHandler(handler)

    # Keep third-party chatter out of INFO logs. Never log request bodies or headers
    # here: they can contain the admin key and, later, AI provider keys.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("psycopg").setLevel(logging.WARNING)
    logging.getLogger("psycopg.pool").setLevel(logging.WARNING)
