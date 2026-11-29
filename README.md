# Trustworthy Agentic Claims Evaluation Framework

An open, verifiable, evaluation-first engineering framework for agentic insurance claims evidence verification and actuarial payout checking.

## Overview

Modern agentic systems must balance autonomy with determinism. This repository implements a controlled, multi-tiered workflow combining:

- Strict Data Contracts: Pydantic schemas and integer-cent precision to prevent floating-point rounding errors.
- Deterministic Code Graders: Independent baseline comparison verifying calculations and state routing without model hallucination.
- Model Context Protocol (Anthropic MCP 2.x): Standardized, reusable tool interfaces for enterprise data access.
- Multi-Cloud Data Telemetry: Integrated analytics across Snowflake Data Cloud and cloud data engines.
- Observability and LLMOps: Native Langfuse tracing, RAGAS retrieval evaluation, and DeepEval automated regression gates.

## Architecture

```mermaid
flowchart LR
    A[Raw Claim Input] --> B[Data Contract & Schemas]
    B --> C[Deterministic Code Baseline]
    B --> D[LangGraph Controlled Graph]
    D --> E[MCP Reusable Tool Interfaces]
    E --> F[Enterprise Data Platform]
    D --> G[Langfuse Observability]
    G --> H[Evaluation Benchmark: RAGAS & DeepEval]
```

## Repository Structure

```text
trustworthy-agentic-claims-eval/
|-- src/claims_eval/       # Core workflow, schemas, and money engine
|-- data/                  # Synthetic claims and policy benchmarks
|-- evals/                 # Benchmark evaluation suites and graders
|-- tests/                 # Unit and edge-case test suites
|-- scripts/               # Pre-push compliance and verification probes
\-- docs/                  # Architecture and evaluation specifications
```

## Quick Start

```bash
# Clone the repository
git clone https://github.com/your-username/trustworthy-agentic-claims-eval.git
cd trustworthy-agentic-claims-eval

# Install dependencies in virtual environment
pip install -e .

# Run test suite
pytest -q
```
