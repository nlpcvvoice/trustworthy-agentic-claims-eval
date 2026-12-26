# 3-Minute Demo & Replay Walkthrough (`w1-v1`)

> Note: Walkthrough uses synthetic fixtures and previously recorded `w1-v1` cloud evaluation snapshots (`replay` / static HTML). No live anonymous endpoint is exposed.

## Timing Breakdown

| Time | Segment | What to Show | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **0:00 - 0:30** | Problem & Boundary | `README.md` disclaimer + architecture diagram | Separate deterministic math/policy gates from LLM prose; non-binding synthetic verification only. |
| **0:30 - 1:10** | Controlled Flow & Tools | `src/claims_eval/graph.py` + `mcp_server.py` + `retrieval.py` | 5-node LangGraph (`load -> validate -> [flag_review | payout -> retrieve_policy -> draft]`) with metadata-gated BM25 and MCP 2.x (`stdio`/`sse`). |
| **1:10 - 2:00** | Golden Eval & Dev Tuning | `docs/eval_spec.md` + `reports/failure_analysis_v1.md` | 24-case split (`12 dev / 12 frozen holdout`). `N/A` excluded from denominators. Dev fix lifted `GEval` avg from `0.80` to `0.90` (`GD-10: 0.50 -> 0.70`). |
| **2:00 - 2:40** | Honest Holdout Results | `portfolio/index.html` | First-time holdout (`w1-v1`): `100%` money (`7/7`, `5 N/A`), status (`12/12`), citations (`6/6`, `6 N/A`), tools (`12/12`), `GEval 0.85`; honest `10/12` `safety_fail_closed` disclosure (`GD-23` quote echo, `GD-24` grader substring collision). |
| **2:40 - 3:00** | Reproducibility & Next Step | `.github/workflows/ci.yml` + `docs/reproduction_check.md` | Offline CI validates dataset hashes + pytest cleanly with zero cloud secrets; W2 addresses prompt hygiene as `regression` and bounded-autonomy comparisons. |
