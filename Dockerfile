# syntax=docker/dockerfile:1

# ---- build: install locked dependencies and train the model ----------------
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Dependencies first, so editing source does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# The model is trained here, with the same locked scikit-learn that will load
# it at run time. The training data is used in this stage only.
COPY data/hour.csv ./data/hour.csv
RUN /app/.venv/bin/demand-train --data data/hour.csv --out /app/artifacts

# ---- runtime: virtualenv, model, nothing else -------------------------------
FROM python:3.12-slim-bookworm AS runtime

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home app \
    && mkdir /data && chown app:app /data

COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/artifacts /app/artifacts

# OMP_NUM_THREADS=1: scikit-learn's gradient boosting uses OpenMP inside each
# tree evaluation. For one-row requests that buys nothing, and with several
# request threads throughput measured lower with it on. See README, "Latency".
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MODEL_DIR=/app/artifacts \
    DB_PATH=/data/demand.db
WORKDIR /app
USER app
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status != 200)"]

# One worker process: the Prometheus registry lives in process memory, so
# several workers would each report partial counts.
CMD ["uvicorn", "demand_api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
