"""Offline tests for Snowflake read-only SQL, table allowlist, and role guards (D17)."""

import pytest

from claims_eval.snowflake_guard import (
    DEFAULT_READONLY_ROLE,
    execute_read_only,
    redact_snowflake_config,
    validate_read_only_sql,
    validate_role_policy,
)


def test_allows_select_on_allowlisted_tables():
    sql_claims = "SELECT claim_id FROM V_FRAUD_RISK_ANALYTICS WHERE claim_id = %s;"
    sql_clauses = (
        "SELECT DOCUMENT_ID FROM DB.CLAIMS_SCHEMA.POLICY_CLAUSES "
        "WHERE UPPER(POLICY_FORM) = %s AND UPPER(JURISDICTION) = %s;"
    )
    assert validate_read_only_sql(sql_claims) == sql_claims
    assert validate_read_only_sql(sql_clauses) == sql_clauses


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "DROP TABLE POLICY_CLAUSES",
        "DELETE FROM V_FRAUD_RISK_ANALYTICS WHERE claim_id = %s",
        "INSERT INTO POLICY_CLAUSES VALUES ('a')",
        "UPDATE POLICY_CLAUSES SET TEXT = 'x'",
        "ALTER TABLE POLICY_CLAUSES ADD COLUMN x INT",
        "GRANT SELECT ON POLICY_CLAUSES TO PUBLIC",
        "CALL SYSTEM$WAIT(1)",
        "SELECT claim_id FROM V_FRAUD_RISK_ANALYTICS; DROP TABLE POLICY_CLAUSES",
        "SELECT claim_id FROM V_FRAUD_RISK_ANALYTICS -- comment",
        "SELECT /* block */ claim_id FROM V_FRAUD_RISK_ANALYTICS",
        "SELECT * FROM AGENT_EVAL_RUN_LOGS",
        "SELECT * FROM AUTO_CLAIMS",
        "SELECT 1",
    ],
)
def test_blocks_writes_comments_multistatement_and_disallowed_tables(bad_sql):
    with pytest.raises(ValueError):
        validate_read_only_sql(bad_sql)


def test_execute_read_only_blocks_before_cursor_call():
    calls = []

    class FakeCursor:
        def execute(self, sql, params):
            calls.append((sql, params))

    cur = FakeCursor()
    with pytest.raises(ValueError):
        execute_read_only(cur, "DELETE FROM POLICY_CLAUSES", ())
    assert calls == []

    execute_read_only(cur, "SELECT claim_id FROM V_FRAUD_RISK_ANALYTICS WHERE claim_id = %s", ("CLM-1",))
    assert len(calls) == 1
    assert calls[0][1] == ("CLM-1",)


def test_validate_role_policy():
    assert validate_role_policy("", disallow_admin_role=False) == DEFAULT_READONLY_ROLE
    assert validate_role_policy("CLAIMS_READONLY_ROLE", disallow_admin_role=True) == "CLAIMS_READONLY_ROLE"
    for admin_role in ("ACCOUNTADMIN", "SECURITYADMIN", "USERADMIN", "SYSADMIN", "ORGADMIN"):
        with pytest.raises(ValueError):
            validate_role_policy(admin_role, disallow_admin_role=True)


def test_redact_snowflake_config_strips_secrets():
    redacted = redact_snowflake_config(
        {
            "account": "acct-secret",
            "user": "user-secret",
            "password": "pw-secret",
            "warehouse": "WH_DEMO",
            "database": "DB_DEMO",
            "schema": "CLAIMS_SCHEMA",
            "role": "CLAIMS_READONLY_ROLE",
        }
    )
    assert "acct-secret" not in str(redacted)
    assert "user-secret" not in str(redacted)
    assert "pw-secret" not in str(redacted)
    assert redacted["has_account"] is True
    assert redacted["has_user"] is True
    assert redacted["has_secret"] is True
    assert redacted["role"] == "CLAIMS_READONLY_ROLE"
