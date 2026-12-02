ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE} AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./

FROM base AS api
RUN uv sync --frozen --no-dev
COPY pneumonia/ pneumonia/
CMD [".venv/bin/uvicorn", "pneumonia.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS ui
RUN uv sync --frozen --only-group ui
COPY ui/ ui/
CMD [".venv/bin/streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
