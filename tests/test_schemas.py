from claims_eval.schemas import ClaimEvidenceInput, ProcessingStatus

def test_claim_input_schema():
    data = {"case_id": "CASE-101", "question": "Verify damage"}
    obj = ClaimEvidenceInput(**data)
    assert obj.case_id == "CASE-101"

def test_processing_status_enum():
    assert ProcessingStatus.COMPLETE == "COMPLETE"
    assert ProcessingStatus.NEEDS_REVIEW == "NEEDS_REVIEW"
