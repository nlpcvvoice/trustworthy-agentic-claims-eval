"""Offline authentication and default-deny tests for SSE MCP server and client (D16)."""

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from claims_eval.mcp_client import _sanitize_error_detail, build_auth_headers
from claims_eval.mcp_server import BearerAuthMiddleware, SCHEMA_VERSION, build_sse_app


def _make_protected_test_app(expected_token: str, require_auth: bool = False) -> Starlette:
    async def healthz(_request):
        return JSONResponse({"status": "ok", "schema_version": SCHEMA_VERSION})

    async def sse_stub(_request):
        return JSONResponse({"stream": "ready"})

    app = Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/sse", sse_stub, methods=["GET"]),
        ]
    )
    app.add_middleware(
        BearerAuthMiddleware,
        expected_token=expected_token,
        require_auth=require_auth,
    )
    return app


def test_build_auth_headers_precedence_and_immutability(monkeypatch):
    monkeypatch.delenv("MCP_ID_TOKEN", raising=False)
    monkeypatch.delenv("MCP_AUTH_TOKEN", raising=False)
    assert build_auth_headers() is None

    monkeypatch.setenv("MCP_AUTH_TOKEN", "env-auth-tok")
    assert build_auth_headers() == {"Authorization": "Bearer env-auth-tok"}

    monkeypatch.setenv("MCP_ID_TOKEN", "env-id-tok")
    assert build_auth_headers() == {"Authorization": "Bearer env-id-tok"}

    caller_headers = {"X-Trace": "t1"}
    merged = build_auth_headers(headers=caller_headers)
    assert merged == {"X-Trace": "t1", "Authorization": "Bearer env-id-tok"}
    assert "Authorization" not in caller_headers

    existing_auth = {"authorization": "Bearer existing-tok"}
    assert build_auth_headers(headers=existing_auth) == existing_auth

    assert build_auth_headers(bearer_token=" explicit-tok ", headers=existing_auth) == {
        "Authorization": "Bearer explicit-tok"
    }


def test_build_auth_headers_rejects_blank_explicit_token():
    with pytest.raises(ValueError):
        build_auth_headers(bearer_token="   ")


def test_sanitize_error_detail_redacts_token():
    msg = _sanitize_error_detail("Failed with token super-secret-val", "super-secret-val")
    assert "super-secret-val" not in msg
    assert "[REDACTED]" in msg


def test_bearer_middleware_allows_healthz_without_token():
    client = TestClient(_make_protected_test_app("test-token-123", require_auth=True))
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "schema_version": SCHEMA_VERSION}


def test_bearer_middleware_denies_missing_malformed_and_wrong_tokens():
    secret = "expected-d16-token"
    client = TestClient(_make_protected_test_app(secret, require_auth=True))

    missing = client.get("/sse")
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"
    assert missing.json() == {"error": "unauthorized"}

    wrong_scheme = client.get("/sse", headers={"Authorization": f"Basic {secret}"})
    assert wrong_scheme.status_code == 401
    assert secret not in wrong_scheme.text

    wrong_token = client.get("/sse", headers={"Authorization": "Bearer wrong-value"})
    assert wrong_token.status_code == 401
    assert "wrong-value" not in wrong_token.text


def test_bearer_middleware_accepts_valid_token():
    secret = "expected-d16-token"
    client = TestClient(_make_protected_test_app(secret, require_auth=True))
    resp = client.get("/sse", headers={"Authorization": f"Bearer {secret}"})
    assert resp.status_code == 200
    assert resp.json() == {"stream": "ready"}


def test_bearer_middleware_fails_closed_when_required_but_missing():
    client = TestClient(_make_protected_test_app("", require_auth=True))
    resp = client.get("/sse")
    assert resp.status_code == 503
    assert resp.json() == {"error": "auth_not_configured"}
    assert client.get("/healthz").status_code == 200


def test_build_sse_app_enforces_auth_when_configured():
    app = build_sse_app(auth_token="runtime-token", require_auth=True)
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/sse").status_code == 401
    assert client.get("/messages/").status_code == 401
