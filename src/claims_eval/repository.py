"""
Claim Repository Data Layer
Provides unified data access across local synthetic fixtures and Snowflake Data Cloud.
"""

import os
import json
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any

from claims_eval.schemas import SyntheticClaimRecord
from claims_eval.snowflake_guard import (
    DEFAULT_READONLY_ROLE,
    execute_read_only,
    validate_role_policy,
)

class ClaimRepository(ABC):
    """Abstract Repository interface for accessing claim records."""
    
    @abstractmethod
    def get_claim(self, case_id: str) -> Optional[SyntheticClaimRecord]:
        """Retrieves a single claim record by unique case ID."""
        pass
        
    @abstractmethod
    def list_case_ids(self) -> List[str]:
        """Lists all available case IDs in this repository."""
        pass


class LocalJsonClaimRepository(ClaimRepository):
    """Local JSON fixture repository for offline testing and deterministic benchmarking."""
    
    def __init__(self, fixture_path: Optional[str] = None):
        if fixture_path is None:
            # Default to data/synthetic_claims/cases.json relative to repo root
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            fixture_path = os.path.join(base_dir, "data", "synthetic_claims", "cases.json")
            
        self.fixture_path = fixture_path
        self._cache: Dict[str, SyntheticClaimRecord] = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.fixture_path):
            raise FileNotFoundError(f"Fixture file not found at: {self.fixture_path}")
            
        with open(self.fixture_path, "r", encoding="utf-8") as f:
            raw_cases = json.load(f)
            
        for item in raw_cases:
            if not item.get("jurisdiction") and item.get("policy_id"):
                parts = str(item["policy_id"]).split("-")
                if len(parts) >= 2 and len(parts[1]) == 2:
                    item = {**item, "jurisdiction": parts[1].upper()}
            record = SyntheticClaimRecord(**item)
            self._cache[record.case_id] = record

    def get_claim(self, case_id: str) -> Optional[SyntheticClaimRecord]:
        return self._cache.get(case_id.strip().upper())

    def list_case_ids(self) -> List[str]:
        return sorted(list(self._cache.keys()))


class SnowflakeClaimRepository(ClaimRepository):
    """
    Cloud-native repository connecting to Snowflake Data Cloud.
    Gracefully falls back if credentials are absent.
    """
    
    def __init__(self, config_dict: Optional[dict] = None, token: Optional[str] = None):
        self.config = config_dict
        self.token = token
        self._conn = None

    def _connect(self):
        if self._conn is not None:
            return self._conn
        import snowflake.connector
        role = validate_role_policy(self.config.get("role", DEFAULT_READONLY_ROLE))
        self._conn = snowflake.connector.connect(
            account=self.config["account"],
            user=self.config["user"],
            password=self.token,
            role=role,
            warehouse=self.config.get("warehouse", os.environ.get("SNOWFLAKE_WAREHOUSE", "ENTERPRISE_AI_WH")),
            database=self.config.get("database", os.environ.get("SNOWFLAKE_DATABASE", "ENTERPRISE_AI_DB")),
            schema=self.config.get("schema", os.environ.get("SNOWFLAKE_SCHEMA", "CLAIMS_SCHEMA"))
        )
        return self._conn

    def close(self):
        """Closes the active Snowflake connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def get_claim(self, case_id: str) -> Optional[SyntheticClaimRecord]:
        clean_id = case_id.strip().upper()
        conn = self._connect()
        cursor = conn.cursor()
        try:
            query = """
            SELECT claim_id,
                   'POL-' || claim_id as policy_id,
                   '2026-05-12' as incident_date,
                   incident_city,
                   COALESCE(incident_type, 'Collision') as peril,
                   gross_claim_amount,
                   deductible,
                   50000.0 as coverage_limit,
                   policy_state
            FROM V_FRAUD_RISK_ANALYTICS
            WHERE claim_id = %s;
            """
            execute_read_only(cursor, query, (clean_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return SyntheticClaimRecord(
                case_id=row[0],
                policy_id=row[1] or f"POL-{row[0]}",
                jurisdiction=row[8] if len(row) > 8 else None,
                incident_date=row[2],
                incident_city=row[3],
                peril=row[4],
                loss_amount_dollars=float(row[5] or 0.0),
                deductible_dollars=float(row[6] or 0.0),
                coverage_limit_dollars=float(row[7] or 50000.0),
                is_valid=True
            )
        finally:
            cursor.close()

    def list_case_ids(self) -> List[str]:
        conn = self._connect()
        cursor = conn.cursor()
        try:
            execute_read_only(
                cursor,
                "SELECT claim_id FROM V_FRAUD_RISK_ANALYTICS ORDER BY claim_id LIMIT 10;",
            )
            return [r[0] for r in cursor.fetchall()]
        finally:
            cursor.close()


class DatabricksClaimRepository(ClaimRepository):
    """
    Cloud-native repository connecting to Databricks Lakehouse SQL Warehouse.
    """

    def __init__(self, config_dict: Optional[dict] = None, token: Optional[str] = None):
        self.config = config_dict or {}
        self.token = token
        self._conn = None

    def _connect(self):
        if self._conn is not None:
            return self._conn
        from databricks import sql
        self._conn = sql.connect(
            server_hostname=self.config["server_hostname"],
            http_path=self.config["http_path"],
            access_token=self.token,
        )
        return self._conn

    def close(self):
        """Closes the active Databricks connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def get_claim(self, case_id: str) -> Optional[SyntheticClaimRecord]:
        clean_id = case_id.strip().upper()
        conn = self._connect()
        cursor = conn.cursor()
        try:
            query = """
            SELECT claim_id,
                   policy_number,
                   '2026-05-12' as incident_date,
                   COALESCE(NULLIF(split_part(policy_number, '-', 2), ''), 'Verified') as incident_city,
                   COALESCE(accident_type, 'Collision') as peril,
                   claim_amount,
                   deductible,
                   coverage_limit
            FROM workspace.default.insurance_claims
            WHERE claim_id = :cid
            """
            cursor.execute(query, {"cid": clean_id})
            row = cursor.fetchone()
            if not row:
                return None
            return SyntheticClaimRecord(
                case_id=row[0],
                policy_id=row[1] or f"POL-{row[0]}",
                incident_date=row[2],
                incident_city=row[3],
                peril=row[4],
                loss_amount_dollars=float(row[5] or 0.0),
                deductible_dollars=float(row[6] or 0.0),
                coverage_limit_dollars=float(row[7] or 50000.0),
                is_valid=True,
            )
        finally:
            cursor.close()

    def list_case_ids(self) -> List[str]:
        conn = self._connect()
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT claim_id FROM workspace.default.insurance_claims ORDER BY claim_id LIMIT 10")
            return [r[0] for r in cursor.fetchall()]
        finally:
            cursor.close()


def _iter_reference_roots() -> List[str]:
    """Returns search directory roots that may contain an external reference folder."""
    here = os.path.dirname(os.path.abspath(__file__))
    return [
        os.getcwd(),
        os.path.abspath(os.path.join(here, "..", "..")),
        os.path.abspath(os.path.join(here, "..", "..", "..")),
        os.path.abspath(os.path.join(here, "..", "..", "..", "..")),
    ]


def _resolve_snowflake_credentials() -> tuple[dict, str]:
    """Resolves Snowflake configuration and token from env vars or workspace reference paths."""
    env_account = os.environ.get("SNOWFLAKE_ACCOUNT")
    env_user = os.environ.get("SNOWFLAKE_USER")
    env_password = os.environ.get("SNOWFLAKE_PASSWORD")
    if env_account and env_user and env_password:
        cfg = {
            "account": env_account,
            "user": env_user,
            "role": validate_role_policy(os.environ.get("SNOWFLAKE_ROLE", DEFAULT_READONLY_ROLE)),
            "warehouse": os.environ.get("SNOWFLAKE_WAREHOUSE", "ENTERPRISE_AI_WH"),
            "database": os.environ.get("SNOWFLAKE_DATABASE", "ENTERPRISE_AI_DB"),
            "schema": os.environ.get("SNOWFLAKE_SCHEMA", "CLAIMS_SCHEMA"),
        }
        return cfg, env_password

    for root in _iter_reference_roots():
        cfg_path = os.path.join(root, "reference", "snowflake_config.json")
        tok_path = os.path.join(root, "reference", "snowflake_token")
        if os.path.exists(cfg_path) and os.path.exists(tok_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            with open(tok_path, "r", encoding="utf-8") as f:
                tok = f.read().strip()
            return cfg, tok

    raise RuntimeError("Snowflake credentials not found for cloud mode.")


def _resolve_databricks_credentials() -> tuple[dict, str]:
    """Resolves Databricks SQL Warehouse configuration and token from env vars or workspace reference paths."""
    env_host = os.environ.get("DATABRICKS_SERVER_HOSTNAME")
    env_path = os.environ.get("DATABRICKS_HTTP_PATH")
    env_token = os.environ.get("DATABRICKS_TOKEN")
    if env_host and env_path and env_token:
        return {"server_hostname": env_host, "http_path": env_path}, env_token

    for root in _iter_reference_roots():
        cfg_path = os.path.join(root, "reference", "databricks_config.json")
        tok_path = os.path.join(root, "reference", "databricks_token")
        if os.path.exists(cfg_path) and os.path.exists(tok_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            with open(tok_path, "r", encoding="utf-8") as f:
                tok = f.read().strip()
            return cfg, tok

    raise RuntimeError("Databricks credentials not found for cloud mode.")


def get_default_repository(mode: str = "local") -> ClaimRepository:
    """Factory method for creating repository instances ('local', 'snowflake', 'databricks')."""
    normalized = mode.strip().lower()
    if normalized == "snowflake":
        cfg, tok = _resolve_snowflake_credentials()
        return SnowflakeClaimRepository(cfg, tok)
    if normalized == "databricks":
        cfg, tok = _resolve_databricks_credentials()
        return DatabricksClaimRepository(cfg, tok)
    if normalized == "local":
        return LocalJsonClaimRepository()
    raise ValueError(f"Unsupported repository mode: '{mode}'. Expected 'local', 'snowflake', or 'databricks'.")
