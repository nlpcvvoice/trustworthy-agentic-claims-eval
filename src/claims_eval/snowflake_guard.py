"""Least-privilege SQL and role guards for Snowflake read-only access (D17)."""

import os
import re
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Tuple

DEFAULT_READONLY_ROLE = "CLAIMS_READONLY_ROLE"

ALLOWED_READ_TABLES: FrozenSet[str] = frozenset(
    {
        "V_FRAUD_RISK_ANALYTICS",
        "POLICY_CLAUSES",
    }
)

DISALLOWED_ADMIN_ROLES: FrozenSet[str] = frozenset(
    {
        "ACCOUNTADMIN",
        "SECURITYADMIN",
        "USERADMIN",
        "SYSADMIN",
        "ORGADMIN",
    }
)

_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE|"
    r"GRANT|REVOKE|COPY|PUT|GET|REMOVE|CALL|EXEC|EXECUTE|USE|SHOW|DESCRIBE|SET"
    r")\b",
    flags=re.IGNORECASE,
)

_TABLE_REF_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_$.]*)",
    flags=re.IGNORECASE,
)


def validate_read_only_sql(
    sql: str,
    allowed_tables: FrozenSet[str] = ALLOWED_READ_TABLES,
) -> str:
    """Validates that SQL is a single SELECT statement referencing only allowed tables."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query must be a non-empty string.")

    stripped = sql.strip()
    if "--" in stripped or "/*" in stripped or "*/" in stripped:
        raise ValueError("SQL comments are not allowed in read-only queries.")

    body = stripped[:-1].strip() if stripped.endswith(";") else stripped
    if ";" in body:
        raise ValueError("Multiple SQL statements are not allowed.")

    if not re.match(r"^SELECT\b", body, flags=re.IGNORECASE):
        raise ValueError("Only SELECT queries are permitted on the read-only path.")

    # Ignore single-quoted string literals when checking keywords/table references.
    without_literals = re.sub(r"'([^']|'')*'", "''", body)

    forbidden_hit = _FORBIDDEN_SQL_KEYWORDS.search(without_literals)
    if forbidden_hit:
        raise ValueError(
            f"Disallowed SQL keyword '{forbidden_hit.group(1).upper()}' in read-only query."
        )

    referenced = _TABLE_REF_PATTERN.findall(without_literals)
    if not referenced:
        raise ValueError("Read-only query must explicitly reference an allowlisted table.")

    upper_allowed = {t.upper() for t in allowed_tables}
    for ref in referenced:
        leaf = ref.split(".")[-1].upper()
        if leaf not in upper_allowed:
            raise ValueError(f"Table or view '{leaf}' is not in the read-only allowlist.")

    return stripped


def validate_role_policy(
    role: str,
    disallow_admin_role: Optional[bool] = None,
) -> str:
    """Enforces least-privilege role rules when SNOWFLAKE_DISALLOW_ADMIN_ROLE=1."""
    clean_role = (role or "").strip() or DEFAULT_READONLY_ROLE
    enforce = (
        os.environ.get("SNOWFLAKE_DISALLOW_ADMIN_ROLE", "").strip().lower()
        in ("1", "true", "yes")
        if disallow_admin_role is None
        else bool(disallow_admin_role)
    )
    if enforce and clean_role.upper() in DISALLOWED_ADMIN_ROLES:
        raise ValueError(
            f"Admin Snowflake role '{clean_role}' is blocked when SNOWFLAKE_DISALLOW_ADMIN_ROLE=1."
        )
    return clean_role


def execute_read_only(
    cursor: Any,
    sql: str,
    params: Tuple[Any, ...] | Iterable[Any] = (),
    allowed_tables: FrozenSet[str] = ALLOWED_READ_TABLES,
) -> Any:
    """Runs a validated single SELECT statement with bound parameters."""
    checked = validate_read_only_sql(sql, allowed_tables=allowed_tables)
    return cursor.execute(checked, tuple(params))


def redact_snowflake_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Returns non-sensitive metadata safe for structured diagnostics."""
    safe_keys = ("warehouse", "database", "schema", "role")
    out: Dict[str, Any] = {k: cfg[k] for k in safe_keys if k in cfg}
    out["has_account"] = bool(cfg.get("account"))
    out["has_user"] = bool(cfg.get("user"))
    out["has_secret"] = bool(cfg.get("password") or cfg.get("token"))
    return out
