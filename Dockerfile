FROM python:3.12-slim

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml ./
COPY src ./src
COPY backend ./backend
COPY bench ./bench
COPY ui ./ui

RUN uv sync --no-dev

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "conv_intel.api:app", "--host", "0.0.0.0", "--port", "8000"]
