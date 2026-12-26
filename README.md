# Trustworthy Agentic Claims Evaluation Framework

[![CI](https://github.com/nlpcvvoice/trustworthy-agentic-claims-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/nlpcvvoice/trustworthy-agentic-claims-eval/actions/workflows/ci.yml)

An open, verifiable, evaluation-first engineering framework for agentic insurance claims evidence verification and illustrative payout checking.

> **Disclaimer**: All datasets, policy clauses, and claim records are synthetic or illustrative demo data. Outputs are NOT legally binding coverage, denial, or payment decisions.

## Overview

Modern agentic systems must balance autonomy with determinism. This repository implements a controlled workflow combining:

- **Strict Data Contracts**: Pydantic schemas and integer-cent arithmetic (`money.py`) preventing floating-point rounding drift.
- **Deterministic Control Baseline**: Model-free reference pipeline (`baseline.py`) owning payout math, routing checks, and policy citations.
- **Controlled LangGraph Workflow**: Fixed state machine (`graph.py`) with prompt-injection delimiters, graceful fallback, and real BYOK OpenAI-compatible LLM integration (`model_client.py`).
- **Metadata-Gated Policy Retrieval**: Strict form, jurisdiction, and effective-date pre-filtering plus deterministic English Okapi BM25 (`retrieval.py`).
- **Anthropic MCP 2.x Tool Layer**: Reusable `stdio` and `sse` tool server/client (`mcp_server.py`, `mcp_client.py`) backed by local JSON, Snowflake Data Cloud, or Databricks SQL connectors.
- **Observability & Evaluation**: Langfuse v4 tracing/score writeback, RAGAS (`Faithfulness`, `ContextPrecisionWithoutReference`), DeepEval (`ToolCorrectnessMetric`, `GEval`), and a SHA-256 hashed 24-case Golden Dataset (`12 dev / 12 holdout`).

## Architecture

```mermaid
flowchart LR
    A["Claim Input"] --> B["Pydantic Schemas & Money Engine"]
    B --> C["Deterministic Baseline"]
    B --> D["Controlled LangGraph State Machine"]
    D --> E["MCP 2.x Tools (stdio / SSE)"]
    E --> F["Local JSON / Snowflake / Databricks"]
    E --> R["Metadata-Gated BM25 Policy Retrieval"]
    D --> G["Langfuse v4 Traces & Scores"]
    C & D --> H["Code Graders + RAGAS + DeepEval"]
    H --> I["Snowflake Eval Audit Logs & HTML Release Report"]
```

## Repository Structure

```text
trustworthy-agentic-claims-eval/
|-- .github/workflows/ci.yml        # Offline CI gate (dataset validation + pytest)
|-- data/
|   |-- demo_policies/clauses.json  # Synthetic policy clauses with version/state/date metadata
|   \-- golden_dataset/cases.json   # 24-case golden dataset (12 dev / 12 holdout, SHA-256 hashed)
|-- deploy/mcp/                     # Non-root Dockerfile & protected Cloud Run checklist
|-- docs/                           # Evaluation spec, SDK versions, demo script, repro log
|-- portfolio/index.html            # Static public portfolio showcase (no live anon endpoint)
|-- reports/failure_analysis_v1.md  # D6 dev failure taxonomy and tuning record
|-- scripts/validate_dataset.py     # Golden dataset structural & hash integrity validator
|-- src/claims_eval/                # Core workflow, MCP, retrieval, graders, RAGAS, DeepEval
\-- tests/                          # Offline unit tests + env-gated live integration tests
```

## Quick Start (Offline Reproduction)

```bash
git clone https://github.com/<your-username>/trustworthy-agentic-claims-eval.git
cd trustworthy-agentic-claims-eval

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[eval]"

# 1. Verify 24-case golden dataset schema, splits, and SHA-256 hashes
python scripts/validate_dataset.py

# 2. Run offline test suite (live cloud tests stay skipped without env flags)
pytest -q

# 3. Run offline D5/D6 dev comparison (holdout remains locked by default)
python -m claims_eval.eval_runner --split dev --target baseline,workflow
```

## Optional Live Cloud / LLM Verification

Live tests require external credentials supplied via environment variables (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `SNOWFLAKE_*`, `LANGFUSE_*`) and are never executed in free CI by default:

```bash
RUN_LIVE_SNOWFLAKE_TESTS=1 RUN_LIVE_D3_TESTS=1 RUN_LIVE_D4_RAGAS=1 pytest -q
```

## Release Snapshot (`w1-v1`)

See [`portfolio/index.html`](portfolio/index.html) for the static one-page summary covering stratified denominators, honest holdout findings (`GD-23`, `GD-24`, `GD-12`), fallback behavior, and provenance hashes.
