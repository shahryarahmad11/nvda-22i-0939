# Multi-stage build. Each stage carries only what its service needs.
#   app    : prediction service + agent (runtime deps, pytest for in-deployment `make test`)
#   mlflow : tracking server = app layers + full mlflow (reuses numpy/pandas/sklearn, no re-download)
#   mock   : development-only contract mock (compose profile "dev")

FROM python:3.11-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
# make: `make test` / `make train` inside the deployment
RUN apt-get update && apt-get install -y --no-install-recommends make \
    && apt-get clean && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
# BuildKit cache mount: finished wheels survive a failed/slow build; not stored in the image
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt "pytest>=8"
COPY pyproject.toml Makefile ./
COPY src ./src
COPY tests ./tests
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}
RUN useradd -m -u 10001 app && mkdir -p /evidence /state /models /data \
    && chown -R app /evidence /state /models /data /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM app AS mlflow
USER root
RUN --mount=type=cache,target=/root/.cache/pip pip install "mlflow>=2.16,<3"
EXPOSE 5000
HEALTHCHECK NONE
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]

FROM app AS mock
COPY --chown=app mock_market ./mock_market
ENV PYTHONPATH=/app/src:/app
HEALTHCHECK NONE
CMD ["uvicorn", "mock_market.server:app", "--host", "0.0.0.0", "--port", "9000"]
