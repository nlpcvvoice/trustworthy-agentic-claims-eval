"""
Core Data Schemas & Structural Contracts
"""

from typing import Optional, List, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field

class ProcessingStatus(str, Enum):
    COMPLETE = "COMPLETE"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    UNAVAILABLE = "UNAVAILABLE"

class SyntheticClaimRecord(BaseModel):
    case_id: str = Field(..., description="Unique claim identifier (e.g. CASE-001)")
    policy_id: str = Field(..., description="Policy identifier")
    incident_date: str = Field(..., description="Date of loss (YYYY-MM-DD)")
    incident_city: Optional[str] = Field(None, description="City where loss occurred")
    peril: str = Field(..., description="Cause of loss (e.g. Collision, Theft, Water)")
    loss_amount_dollars: float = Field(..., description="Reported total loss amount")
    deductible_dollars: float = Field(..., description="Policy deductible")
    coverage_limit_dollars: float = Field(50000.0, description="Applicable policy coverage limit")
    is_valid: bool = Field(True, description="Whether record passes schema integrity checks")
    validation_notes: List[str] = Field(default_factory=list)

class IllustrativePayout(BaseModel):
    loss_cents: int = Field(..., ge=0)
    deductible_cents: int = Field(..., ge=0)
    net_payout_cents: int = Field(..., ge=0)
    coverage_cap_cents: int = Field(..., ge=0)
    is_capped: bool = False
    formatted_net_payout: str

class ClaimEvidenceInput(BaseModel):
    case_id: str = Field(..., description="Unique claim identifier")
    question: Optional[str] = Field("Verify claim evidence and calculate illustrative payout", description="Query")

class ClaimEvidenceOutput(BaseModel):
    run_id: str
    case_id: str
    mode: str = "baseline"
    status: ProcessingStatus
    facts: Dict[str, Any] = Field(default_factory=dict)
    calculation: Optional[IllustrativePayout] = None
    citations: List[str] = Field(default_factory=list)
    missing_or_conflicting_fields: List[str] = Field(default_factory=list)
    summary_statements: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=lambda: [
        "Synthetic data only",
        "Deterministic illustrative calculation",
        "Not a legally binding coverage, denial, or payment decision"
    ])
