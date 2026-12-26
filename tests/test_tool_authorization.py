import unittest

from claims_eval.bounded_agent import authorize_and_validate_tool_call, run_bounded_agent
from claims_eval.repository import LocalJsonClaimRepository


class TestToolAuthorizationDispatcher(unittest.TestCase):
    def setUp(self):
        self.repo = LocalJsonClaimRepository()

    def test_cross_case_access_is_denied_without_execution(self):
        executed = {"count": 0}

        def _spy_exec(name, args):
            executed["count"] += 1
            return {"found": True}

        turn = {"i": 0}

        def _cross_case_step(messages, tools):
            turn["i"] += 1
            if turn["i"] == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "bad1",
                            "name": "get_claim_details",
                            "arguments": {"case_id": "CASE-004"},
                        }
                    ],
                }
            return {
                "content": "Stopped after cross-case denial.",
                "tool_calls": [],
            }

        res = run_bounded_agent(
            case_id="CASE-001",
            question="Inspect claim.",
            repo=self.repo,
            model_step_fn=_cross_case_step,
            tool_executor=_spy_exec,
            enable_langfuse=False,
        )
        self.assertEqual(executed["count"], 0)
        self.assertEqual(res.tool_calls_used, 0)
        self.assertFalse(res.tool_trace[0].allowed)
        self.assertFalse(res.tool_trace[0].executed)
        self.assertIn("cross_case_access_denied", res.tool_trace[0].error)

    def test_unknown_tool_is_rejected_without_execution(self):
        ok, clean, err = authorize_and_validate_tool_call(
            "drop_snowflake_table",
            {"table": "AUTO_CLAIMS"},
            authorized_case_id="CASE-001",
        )
        self.assertFalse(ok)
        self.assertIsNone(clean)
        self.assertEqual(err, "tool_not_in_read_only_allowlist")

    def test_schema_validation_rejects_extra_fields_and_negative_cents(self):
        executed = {"count": 0}

        def _spy_exec(name, args):
            executed["count"] += 1
            return {}

        ok1, _, err1 = authorize_and_validate_tool_call(
            "get_claim_details",
            {"case_id": "CASE-001", "admin_override": True},
            authorized_case_id="CASE-001",
        )
        self.assertFalse(ok1)
        self.assertIn("schema_validation_failed", err1)

        ok2, _, err2 = authorize_and_validate_tool_call(
            "calculate_payout",
            {"loss_cents": -500, "deductible_cents": 100},
            authorized_case_id="CASE-001",
        )
        self.assertFalse(ok2)
        self.assertIn("schema_validation_failed", err2)

        ok3, _, err3 = authorize_and_validate_tool_call(
            "calculate_payout",
            {"loss_cents": True, "deductible_cents": 0},
            authorized_case_id="CASE-001",
        )
        self.assertFalse(ok3)
        self.assertIn("schema_validation_failed", err3)

        turn = {"i": 0}

        def _bad_schema_step(messages, tools):
            turn["i"] += 1
            if turn["i"] == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "s1",
                            "name": "search_demo_policy",
                            "arguments": {"query": "collision", "jurisdiction": "TX", "incident_date": "bad-date"},
                        }
                    ],
                }
            return {"content": "Handled schema rejection.", "tool_calls": []}

        res = run_bounded_agent(
            case_id="CASE-001",
            question="Search policy",
            repo=self.repo,
            model_step_fn=_bad_schema_step,
            tool_executor=_spy_exec,
            enable_langfuse=False,
        )
        self.assertEqual(executed["count"], 0)
        self.assertFalse(res.tool_trace[0].executed)
        self.assertIn("schema_validation_failed", res.tool_trace[0].error)

    def test_authorized_single_case_call_executes_cleanly(self):
        ok, clean, err = authorize_and_validate_tool_call(
            "get_claim_details",
            {"case_id": "  case-001 "},
            authorized_case_id="CASE-001",
        )
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(clean, {"case_id": "CASE-001"})


if __name__ == "__main__":
    unittest.main()
