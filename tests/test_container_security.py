"""Offline security and hardening tests for the MCP container artifacts (D15)."""

import pathlib
import re

from starlette.testclient import TestClient

from claims_eval.mcp_server import SCHEMA_VERSION, mcp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCKERFILE = REPO_ROOT / "deploy" / "mcp" / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"


def test_dockerignore_excludes_secrets_and_holdout_assets():
    text = DOCKERIGNORE.read_text(encoding="utf-8")
    lines = {line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")}
    required_exclusions = {
        ".git",
        ".env",
        "*.env",
        "*.token",
        "*.key",
        "*.pem",
        "reference",
        "reports",
        "tests",
        "data/golden_dataset",
    }
    missing = required_exclusions - lines
    assert not missing, f"Missing .dockerignore exclusions: {sorted(missing)}"


def test_dockerfile_hardening_controls():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "AS builder" in text
    assert "AS runtime" in text
    assert "USER 10001:10001" in text
    assert "/usr/sbin/nologin" in text
    assert "--no-create-home" in text
    assert "PYTHONDONTWRITEBYTECODE=1" in text
    assert "PYTHONUNBUFFERED=1" in text
    assert "HEALTHCHECK" in text
    assert "/healthz" in text
    assert "STOPSIGNAL SIGTERM" in text
    assert "rm -rf /wheels" in text
    # Ensure secrets, reference configs, and holdout fixtures are never copied.
    assert "reference" not in text
    assert "golden_dataset" not in text
    assert not re.search(r"(^|[\s/])\.env(\b|$)", text, flags=re.MULTILINE)
    assert "COPY . " not in text
    # Basic secret-literal guard.
    assert not re.search(r"(API_KEY|PASSWORD|SECRET|TOKEN)\s*=", text, flags=re.IGNORECASE)


def test_mcp_sse_app_exposes_minimal_healthz():
    app = mcp.sse_app()
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "schema_version": SCHEMA_VERSION}
