"""Logging setup shared by the API and the worker."""

import logging
import sys

_LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once; safe to call repeatedly."""
    root = logging.getLogger()
    root.setLevel(level)

    if not any(getattr(h, "_loksewa", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        handler._loksewa = True  # type: ignore[attr-defined]
        root.addHandler(handler)

    # Keep third-party chatter out of INFO logs. Never log request bodies or headers
    # here: they can contain the admin key and, later, AI provider keys.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pymongo").setLevel(logging.WARNING)
