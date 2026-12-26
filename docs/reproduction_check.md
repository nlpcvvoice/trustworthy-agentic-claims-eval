# Reproduction & Clean Environment Check (`w1-v1`)

## 1. Environment & Scope

- **Date**: 2026-12-26
- **Python**: `3.10.12`
- **Install Contract**: `pip install -e ".[eval]"` (includes `ragas` and `deepeval` required by `tests/test_retrieval.py` and `tests/test_graders.py`)
- **Offline CI Workflow**: `.github/workflows/ci.yml` runs `scripts/validate_dataset.py` and `pytest -q` with zero cloud credentials required.

## 2. Recorded Verification Results

| Check | Command | Result | Notes |
| :--- | :--- | :--- | :--- |
| Golden Dataset Integrity | `python scripts/validate_dataset.py` | **PASS** | Verified 24 scenarios (`12 dev / 12 holdout`), 6 categories, pure families, and SHA-256 content hashes. |
| Offline Test Suite (`Venv`) | `pytest -q` | **71 passed, 9 skipped** | All unit, contract, baseline, LangGraph, MCP (`stdio` + local `sse`), retrieval, grader, and provenance tests passed. Live cloud tests stayed skipped behind explicit env flags. |
| Fresh Isolated Venv Download (`./tmp/clean_venv`) | `pip install -e ".[eval]"` | **Blocked by offline sandbox** | Fresh virtualenv creation succeeded; outbound DNS to PyPI was unavailable (`Errno -3 Temporary failure in name resolution`) inside the local offline execution sandbox. Verify full cold download on GitHub Actions CI after push. |

## 3. Known Packaging Note Resolved in D7-A

- Prior `README.md` instructed `pip install -e .` before `pytest -q`, omitting `[eval]` extras (`ragas`, `deepeval`) imported by test modules.
- Fixed in D7-A by updating both `README.md` and `.github/workflows/ci.yml` to install `pip install -e ".[eval]"`, removing the placeholder repo URL, and aligning directory documentation with the actual repository layout.

## 4. Optional Live Verification Commands (Never Run in Free CI)

```bash
RUN_LIVE_SNOWFLAKE_TESTS=1 RUN_LIVE_D3_TESTS=1 RUN_LIVE_D4_RAGAS=1 pytest -q
```
