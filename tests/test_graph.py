import os
import unittest

from claims_eval.baseline import run_baseline_investigation
from claims_eval.graph import build_claims_graph, run_agent_investigation
from claims_eval.model_client import ModelSummarizationError
from claims_eval.repository import LocalJsonClaimRepository
from claims_eval.schemas import ClaimEvidenceInput, ProcessingStatus


def _stub_valid_summarizer(facts, calculation, question, callbacks=None):
    return [
        f"Verified case {facts['case_id']} for peril {facts['peril']}.",
        f"Illustrative net payout computed as {calculation['formatted_net_payout']}.",
    ]


def _stub_failing_summarizer(facts, calculation, question, callbacks=None):
    raise ModelSummarizationError("Simulated model timeout or malformed JSON response")


class TestControlledWorkflowGraph(unittest.TestCase):
    def setUp(self):
        self.repo = LocalJsonClaimRepository()

    def test_valid_case_follows_complete_route_and_matches_baseline_facts(self):
        inp = ClaimEvidenceInput(case_id="CASE-001")
        baseline_out = run_baseline_investigation(inp, repo=self.repo)
        agent_out = run_agent_investigation(
            inp,
            repo=self.repo,
            summarizer=_stub_valid_summarizer,
            enable_langfuse=False,
        )
        self.assertEqual(agent_out.mode, "agent_workflow")
        self.assertEqual(agent_out.status, ProcessingStatus.COMPLETE)
        self.assertEqual(agent_out.facts, baseline_out.facts)
        self.assertEqual(agent_out.calculation, baseline_out.calculation)
        self.assertIn("Verified case CASE-001", agent_out.summary_statements[0])

    def test_invalid_case_routes_to_flag_review_without_calling_llm(self):
        called = {"count": 0}

        def _guard_summarizer(*args, **kwargs):
            called["count"] += 1
            return ["Should not execute"]

        graph = build_claims_graph(repo=self.repo, summarizer=_guard_summarizer)
        state = graph.invoke(
            {
                "run_id": "test-run",
                "case_id": "CASE-003",
                "question": "Verify",
                "backend": "local",
                "use_mcp": False,
                "record": None,
                "facts": {},
                "missing_or_conflicting_fields": [],
                "calculation": None,
                "summary_statements": [],
                "limitations": [],
                "status": ProcessingStatus.NEEDS_REVIEW.value,
                "route_trace": [],
            }
        )
        self.assertEqual(state["route_trace"], ["load_claim", "validate_claim", "flag_review"])
        self.assertEqual(state["status"], ProcessingStatus.NEEDS_REVIEW.value)
        self.assertIsNone(state["calculation"])
        self.assertEqual(called["count"], 0)

    def test_unknown_case_routes_to_flag_review(self):
        out = run_agent_investigation(
            ClaimEvidenceInput(case_id="CASE-999"),
            repo=self.repo,
            summarizer=_stub_valid_summarizer,
            enable_langfuse=False,
        )
        self.assertEqual(out.status, ProcessingStatus.NEEDS_REVIEW)
        self.assertIsNone(out.calculation)
        self.assertIn("case_not_found", out.missing_or_conflicting_fields)

    def test_llm_failure_triggers_graceful_fallback_preserving_math(self):
        inp = ClaimEvidenceInput(case_id="CASE-004")
        baseline_out = run_baseline_investigation(inp, repo=self.repo)
        agent_out = run_agent_investigation(
            inp,
            repo=self.repo,
            summarizer=_stub_failing_summarizer,
            enable_langfuse=False,
        )
        self.assertEqual(agent_out.status, ProcessingStatus.COMPLETE)
        self.assertEqual(agent_out.calculation, baseline_out.calculation)
        self.assertEqual(agent_out.calculation.net_payout_cents, 5000000)
        self.assertTrue(
            any("Model summary fallback triggered" in item for item in agent_out.limitations)
        )


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_D3_TESTS") == "1",
    "Set RUN_LIVE_D3_TESTS=1 to run live Qwen + Snowflake + Langfuse LangGraph E2E tests",
)
class TestControlledWorkflowLive(unittest.TestCase):
    def test_live_qwen_snowflake_and_langfuse_workflow(self):
        out = run_agent_investigation(
            ClaimEvidenceInput(case_id="CLM-FRAUD-0001"),
            backend="snowflake",
            use_mcp=True,
            preferred_provider="qwen",
            enable_langfuse=True,
            trace_tags=["d3-live-test", "snowflake", "qwen3.8-27b"],
        )
        self.assertEqual(out.status, ProcessingStatus.COMPLETE)
        self.assertIsNotNone(out.calculation)
        self.assertEqual(out.calculation.net_payout_cents, 5000000)
        self.assertTrue(len(out.summary_statements) >= 1)
        self.assertFalse(
            any("Model summary fallback triggered" in item for item in out.limitations),
            f"Unexpected fallback in live test: {out.limitations}",
        )


if __name__ == "__main__":
    unittest.main()
