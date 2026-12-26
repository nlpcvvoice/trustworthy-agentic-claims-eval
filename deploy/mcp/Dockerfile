# Multi-stage hardened container for the Claims Evaluation MCP server (SSE mode).
# Build from repository root:
#   docker build -f deploy/mcp/Dockerfile -t claims-mcp:w3-d15 .

FROM python:3.10-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m pip wheel --wheel-dir=/wheels \
    "pydantic>=2.7.0,<3.0.0" \
    "mcp>=2.0.0,<3.0.0" \
    "snowflake-connector-python>=3.12.0,<5.0.0" \
    "uvicorn>=0.30.0,<1.0.0" \
    "starlette>=0.38.0,<2.0.0" \
    "sse-starlette>=2.0.0,<4.0.0"

FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MCP_TRANSPORT=sse \
    PORT=8080

RUN groupadd --gid 10001 --system appuser \
    && useradd --uid 10001 --gid 10001 --system --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /wheels /wheels
RUN python -m pip install --no-index --find-links=/wheels /wheels/*.whl \
    && rm -rf /wheels

COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 data/demo_policies/ ./data/demo_policies/
COPY --chown=10001:10001 data/synthetic_claims/ ./data/synthetic_claims/

USER 10001:10001

EXPOSE 8080

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=3).read()"

CMD ["python", "-m", "claims_eval.mcp_server"]
