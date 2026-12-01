FROM python:3.10-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
ENV MCP_TRANSPORT=sse
ENV PORT=8080

RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY data/ ./data/

RUN pip install --no-cache-dir \
    "pydantic>=2.7.0" \
    "mcp>=2.0.0" \
    "snowflake-connector-python>=3.12.0" \
    "databricks-sql-connector>=4.0.0" \
    "uvicorn>=0.30.0" \
    "starlette>=0.38.0" \
    "sse-starlette>=2.0.0"

USER appuser

EXPOSE 8080

CMD ["python", "-m", "claims_eval.mcp_server"]
