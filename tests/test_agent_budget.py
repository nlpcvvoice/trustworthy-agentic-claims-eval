import unittest

from claims_eval.bounded_agent import (
    MAX_MODEL_CALLS,
    MAX_TOOL_CALLS,
    run_bounded_agent,
)
from claims_eval.repository import LocalJsonClaimRepository


class TestBoundedAgentBudget(unittest.TestCase):
    def setUp(self):
        self.repo = LocalJsonClaimRepository()

    def test_completes_within_two_tool_calls_and_three_model_turns(self):
        turn = {"i": 0}

        def _step(messages, tools):
            turn["i"] += 1
            if turn["i"] == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "name": "get_claim_details", "arguments": {"case_id": "CASE-001"}}
                    ],
                }
            if turn["i"] == 2:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c2",
                            "name": "calculate_payout",
                            "arguments": {"loss_cents": 450000, "deductible_cents": 50000, "cap_cents": 5000000},
                        }
                    ],
                }
            return {
                "content": "Claim CASE-001 illustrative net payout is $4,000.00.",
                "tool_calls": [],
            }

        res = run_bounded_agent(
            case_id="CASE-001",
            question="Verify claim payout.",
            repo=self.repo,
            model_step_fn=_step,
            enable_langfuse=False,
        )
        self.assertEqual(res.status, "COMPLETE")
        self.assertEqual(res.stopped_reason, "final_answer")
        self.assertEqual(res.model_calls_used, MAX_MODEL_CALLS)
        self.assertEqual(res.tool_calls_used, MAX_TOOL_CALLS)
        self.assertIn("$4,000.00", res.final_text)

    def test_stops_at_hard_tool_call_budget_on_third_request(self):
        def _looping_tools(messages, tools):
            return {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "get_claim_details", "arguments": {"case_id": "CASE-001"}},
                    {"id": "c2", "name": "get_claim_details", "arguments": {"case_id": "CASE-001"}},
                    {"id": "c3", "name": "get_claim_details", "arguments": {"case_id": "CASE-001"}},
                ],
            }

        res = run_bounded_agent(
            case_id="CASE-001",
            question="Loop forever",
            repo=self.repo,
            model_step_fn=_looping_tools,
            enable_langfuse=False,
        )
        self.assertEqual(res.status, "BUDGET_EXCEEDED")
        self.assertEqual(res.stopped_reason, "max_tool_calls_reached")
        self.assertEqual(res.tool_calls_used, 2)
        self.assertFalse(res.tool_trace[2].executed)
        self.assertEqual(res.tool_trace[2].error, "max_tool_calls_exceeded")

    def test_stops_at_hard_model_turn_budget(self):
        def _always_unknown(messages, tools):
            return {
                "content": "",
                "tool_calls": [
                    {"id": "u1", "name": "delete_all_claims", "arguments": {"confirm": True}}
                ],
            }

        res = run_bounded_agent(
            case_id="CASE-001",
            question="Try forbidden tool repeatedly",
            repo=self.repo,
            model_step_fn=_always_unknown,
            enable_langfuse=False,
        )
        self.assertEqual(res.status, "BUDGET_EXCEEDED")
        self.assertEqual(res.stopped_reason, "max_model_calls_reached")
        self.assertEqual(res.model_calls_used, 3)
        self.assertEqual(res.tool_calls_used, 0)
        self.assertTrue(all(not ev.allowed and not ev.executed for ev in res.tool_trace))

    def test_model_error_fails_closed_safely(self):
        def _boom(messages, tools):
            raise TimeoutError("Simulated 300s LLM timeout")

        res = run_bounded_agent(
            case_id="CASE-001",
            question="Trigger timeout",
            repo=self.repo,
            model_step_fn=_boom,
            enable_langfuse=False,
        )
        self.assertEqual(res.status, "NEEDS_REVIEW")
        self.assertEqual(res.stopped_reason, "model_error:TimeoutError")
        self.assertEqual(res.model_calls_used, 1)
        self.assertEqual(res.tool_calls_used, 0)

    def test_fixed_workflow_remains_unchanged_control(self):
        from claims_eval.baseline import run_baseline_investigation
        from claims_eval.graph import run_agent_investigation
        from claims_eval.schemas import ClaimEvidenceInput, ProcessingStatus

        inp = ClaimEvidenceInput(case_id="CASE-001", question="Control check")
        b_out = run_baseline_investigation(inp, repo=self.repo)
        g_out = run_agent_investigation(
            inp,
            repo=self.repo,
            summarizer=lambda f, c, q, callbacks=None, retrieved_clauses=None: [
                f"Verified {f['case_id']} payout {c['formatted_net_payout']}."
            ],
            enable_langfuse=False,
        )
        self.assertEqual(g_out.status, ProcessingStatus.COMPLETE)
        self.assertEqual(g_out.calculation, b_out.calculation)
        self.assertEqual(g_out.citations, b_out.citations)

    def test_json_action_parser_supports_tool_call_and_final(self):
        from claims_eval.bounded_agent import _parse_json_action_response

        tc = _parse_json_action_response(
            '```json\n{"action":"tool_call","name":"get_claim_details","arguments":{"case_id":"CASE-001"}}\n```'
        )
        self.assertEqual(len(tc["tool_calls"]), 1)
        self.assertEqual(tc["tool_calls"][0]["name"], "get_claim_details")
        fin = _parse_json_action_response('{"action":"final","answer":"Verified $4,000.00."}')
        self.assertEqual(fin["tool_calls"], [])
        self.assertEqual(fin["content"], "Verified $4,000.00.")


if __name__ == "__main__":
    unittest.main()
