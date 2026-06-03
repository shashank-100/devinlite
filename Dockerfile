# ForgeAgent service image.
# Builds the agent API. Per-task workspaces are created at runtime under /app/workspaces;
# this image deploys the *service*, not a per-task sandbox.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# git is needed by the repository-namespace tools at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first for better layer caching.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Eval/benchmark assets (handy inside the container; optional at runtime).
COPY evaluation ./evaluation
COPY benchmarks ./benchmarks

EXPOSE 8080

# Default to the scripted driver so the container boots without an API key.
ENV FORGE_LLM=scripted \
    FORGE_LOG_JSON=true \
    FORGE_OTEL_ENABLED=false

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8080/health').status==200 else 1)"

CMD ["uvicorn", "forgeagent.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
