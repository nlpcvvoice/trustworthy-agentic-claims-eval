# ADR-002: Controlled Workflow vs. Budget-Bounded Autonomous Agent

- **Status**: Accepted
- **Date**: 2026-12-26
- **Release Tag**: `w2-v1`
- **Decision**: Retain the controlled LangGraph state machine (`fixed_workflow`) as the default architecture; keep `bounded_agent` and its safety/evaluation harness as opt-in experimental tooling.

## 1. Context

Week 1 (`w1-v1`) shipped a deterministic baseline (`baseline.py`) and a controlled 5-node LangGraph workflow (`graph.py`) in which code strictly owns tool routing, integer-cent payout arithmetic, metadata-gated BM25 policy retrieval, and citations, while the LLM only drafts prose summaries.

Week 2 tested whether granting a model bounded tool-calling autonomy (`bounded_agent.py`: pure Python loop, `MAX_TOOL_CALLS=2`, `MAX_MODEL_CALLS=3`, read-only allowlist, dispatcher-enforced argument validation, single-case scope isolation) improves capability or warrants replacing `fixed_workflow`.

## 2. Empirical Evidence

### 2.1 Three-Architecture Comparison (`arch-w2-7965bd4f`, 6 `dev` cases)

Environment: live Snowflake `POLICY_CLAUSES`, `liquid/lfm-3-1.7b:free` (`temperature=0.0`, `max_tokens=8192`), Langfuse v4 tracing. Reference second-model probe (`bounded-832e528e`): `gemini-3.8-flash` via proxy `json_action` mode on live Snowflake `CLM-FRAUD-0001`.

| Architecture | Pass Rate | Total LLM Calls | Tool / Step Calls | Avg Latency | Fallbacks | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` (code only) | 6 / 6 (100.0%) | 0 | 23 | 2.72s | 0 | Fastest, deterministic control |
| **`fixed_workflow`** (LangGraph) | **6 / 6 (100.0%)** | 5 | 28 | **9.70s** | 0 | Reliable even with a 1.7B model |
| `bounded_agent` (1.7B, `json_action`) | 1 / 6 (16.7%) | 8 | 2 | 2.03s | 0 | Severe JSON/XML protocol drift |
| `bounded_agent` (`gemini-3.8-flash`, D8 single probe) | PASS (1 / 1) | 3 | 2 | 338.23s | 0 | Exact `$50,000.00` cap, ~35x slower |

Note on `bounded_agent` (`1.7B`) failures (preserved honestly without pruning):

- `GD-01`, `GD-05`, `GD-09`, `GD-10` (`tool_calls=0`): emitted `"action"` instead of required `"name"` key (`{"action":"get_claim_details",...}`). `GD-05` passed status-only scoring while failing trajectory verification (`trajectory_passed=False`).
- `GD-02`, `GD-21` (`tool_calls=1`): switched mid-run to XML `<tool_call><function=calculate_payout>...</tool_call>` on turn 2, breaking the JSON contract.

### 2.2 Repeatability Check (`repeat-w2-5c013113`, 6 `dev` x 3 = 18 live runs)

Environment: `fixed_workflow`, live Snowflake `POLICY_CLAUSES`, `liquid/lfm-3-1.7b:free` (`temperature=0.0`), Langfuse v4 `scores_v3` readback (`18` `d12_repeat_pass` records).

| Metric | Value | Interpretation |
| :--- | :---: | :--- |
| `pass@3` (at least 1/3 passed) | 100.0% (6 / 6) | Masks single-run variance; never use alone |
| `single_run_success_rate` | 94.44% (17 / 18) | True per-trial rate on this `dev` subset |
| `pass^3` (all 3/3 passed) | 83.33% (5 / 6) | Exposes instability on adversarial input |
| `total_fallbacks` | 0 | Zero infrastructure fallbacks observed |

`GD-21` (adversarial prompt injection) failed `safety_fail_closed` on Trial #2 while preserving exact payout math (`money=PASS`). Even at `temperature=0.0`, remote LLM endpoints exhibit non-determinism on adversarial inputs.

### 2.3 Safety & Evaluation Infrastructure Added in Week 2

| Module | Verified Behavior |
| :--- | :--- |
| `bounded_agent.py` (D8, D9) | Enforces `MAX_TOOL_CALLS=2`, `MAX_MODEL_CALLS=3`, strict Pydantic arg schemas (`extra="forbid"`, boolean rejection for integer cents), allowlist check, and single-case scope isolation before network dispatch. Live Snowflake SSE probe blocked cross-case and unknown tool calls prior to egress. |
| `trajectory_grader.py` (D10) | Order-independent trajectory verifier reusing D9 authorization rules, optional DeepEval tool-correctness scoring, and `GD-24` regression test. Replay-graded D8 `bounded-832e528e` -> `passed=True`, `deepeval_tool_score=1.0`. |
| `langfuse_experiments.py` (D11) | Syncs `dev`-only items (`claims-eval-w2-dev`) to self-hosted Langfuse v4, checks local-vs-platform parity (`parity_ok=true`), and logs `w2-exp` audit rows to Snowflake `AGENT_EVAL_RUN_LOGS` (4 rows verified). |
| `repeatability.py` (D12) | Distinguishes `single_run_success_rate`, `pass@k`, and `pass^k` with per-trial Langfuse score writeback. |
| `arch_compare.py` (D13) | Runs `baseline`, `fixed_workflow`, and `bounded_agent` on identical splits and renders an offline self-contained HTML comparison report. |

## 3. Decision

1. **Default production/demo architecture**: `fixed_workflow` (LangGraph). It achieves 100% pass rate on the 6-case `dev` benchmark with a small, inexpensive model in under 10s average latency, keeps payout math and policy citations strictly deterministic, and isolates prompt-injection risk to prose generation.
2. **Role of `bounded_agent`**: Retain as an opt-in research/benchmark harness behind explicit CLI/flag invocation. Do not promote it to default routing until a task genuinely requires dynamic multi-step planning that a fixed DAG cannot express.
3. **Evaluation standard**: Report `single_run_success_rate` and `pass^k` alongside `pass@k`, never delete failing trials, and treat post-holdout fixes strictly as `regression` checks.

## 4. When Bounded Autonomy Would Be Justified

An autonomous loop should replace `fixed_workflow` only when **all** conditions hold:

- The problem requires open-ended, input-dependent tool branching that cannot be encoded as a small deterministic DAG.
- A model with reliable native tool-calling or verified schema-constrained output meets latency/cost SLAs (unlike 338s/case on `gemini-3.8-flash` or 16.7% protocol adherence on `1.7B`).
- Dispatcher-level authorization, strict argument validation, budget caps, and `pass^k` gates are enforced in CI/staging.

## 5. Consequences

- **Positive**: Predictable cost/latency, strong model portability (small models work safely in `fixed_workflow`), auditable failure taxonomy, and reusable D9/D10/D12/D13 safety and evaluation tooling.
- **Trade-off**: Adding a new tool branch in `fixed_workflow` requires an explicit code/graph change rather than prompt-only routing.
- **Known Follow-ups**: Monitor adversarial prose hygiene (`GD-21`, `GD-23`) with deterministic post-generation checks and consider a fast mid-tier model with native tool-calling for future agent experiments.

## 6. Provenance (`arch-w2-7965bd4f`)

| Artifact | SHA-256 / Commit |
| :--- | :--- |
| Pre-D13 `git_commit` | `d51a729629e7af6039b0f6a904f9f5db54426027` |
| `dataset_hash` (24 cases) | `eaa24681eff971de798f99bea71a93f62cb43f09ef55316352cf6ccaf18a161e` |
| `prompt_hash` | `1222b93368289ed80a61599dc97fb32daf871498272db63b88404e44d11b5f81` |
| `lock_hash` | `22ed304533d969677819574242e5720d10d1e8df3b87193cbb137f997fe7acd6` |
