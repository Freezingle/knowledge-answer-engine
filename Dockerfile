FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Install dependencies first so this layer is cached between code changes.
COPY pyproject.toml README.md ./
RUN mkdir app && touch app/__init__.py \
    && pip install . \
    && rm -rf app

COPY app ./app
# Needed for `docker compose run --rm worker python -m app.ingestion.seed`.
COPY docs ./docs

RUN useradd --create-home --shell /usr/sbin/nologin appuser
USER appuser

# One image, two commands (see compose.yaml): the API and the worker.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
