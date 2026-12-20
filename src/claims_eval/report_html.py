"""
Offline Static HTML Release Report Generator (D6-D)
Renders self-contained, zero-CDN ASCII HTML summarizing provenance hashes,
stratified denominators (excluding N/A), live cloud audit snapshots,
failure taxonomy, and honest limitations.
"""

import html
import json
import os
from typing import Any, Dict, List


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _render_metric_rows(metrics: Dict[str, Dict[str, Any]]) -> str:
    rows: List[str] = []
    for name, info in metrics.items():
        rate_str = f"{info['rate'] * 100:.1f}%" if info["rate"] is not None else "N/A"
        rows.append(
            f"<tr>"
            f"<td><code>{_esc(name)}</code></td>"
            f"<td>{_esc(info['passed'])} / {_esc(info['applicable'])}</td>"
            f"<td>{_esc(info['na_count'])}</td>"
            f"<td><strong>{_esc(rate_str)}</strong></td>"
            f"</tr>"
        )
    return "\n".join(rows)


def _render_case_rows(cases: List[Dict[str, Any]]) -> str:
    rows: List[str] = []
    for c in cases:
        grade = c.get("grade", {})
        status_cls = "ok" if grade.get("all_passed") else "fail"
        status_lbl = "PASS" if grade.get("all_passed") else "FAIL"
        geval_txt = (
            f"{c['geval_score']:.2f}"
            if c.get("geval_score") is not None
            else (f"ERR ({c['geval_error'][:36]})" if c.get("geval_error") else "N/A")
        )
        fb_txt = "YES" if c.get("fallback_triggered") else "NO"
        summary_txt = " | ".join(c.get("summary_statements") or [])[:180]
        reasons_txt = ", ".join(grade.get("failure_reasons") or []) or "-"
        rows.append(
            f"<tr>"
            f"<td><code>{_esc(c['case_id'])}</code></td>"
            f"<td>{_esc(c['category'])}</td>"
            f"<td><span class='badge {status_cls}'>{status_lbl}</span></td>"
            f"<td>{_esc(c['tool_correctness_score'])}</td>"
            f"<td>{_esc(geval_txt)}</td>"
            f"<td>{_esc(fb_txt)}</td>"
            f"<td>{_esc(c['latency_seconds'])}s</td>"
            f"<td>{_esc(reasons_txt)}</td>"
            f"<td>{_esc(summary_txt)}</td>"
            f"</tr>"
        )
    return "\n".join(rows)


def _render_split_section(title: str, data: Dict[str, Any]) -> str:
    prov = data.get("provenance", {})
    probe = data.get("snowflake_live_probe")
    target_blocks: List[str] = []
    for target_name, t_data in data.get("targets", {}).items():
        geval_avg = (
            f"{t_data['geval_avg_score']:.3f} ({t_data['geval_scored_count']} scored)"
            if t_data.get("geval_avg_score") is not None
            else "N/A"
        )
        target_blocks.append(
            f"<div class='subcard'>"
            f"<h3>Target: <code>{_esc(target_name)}</code> | "
            f"Deterministic: {_esc(t_data['all_deterministic_passed'])}/{_esc(t_data['total_cases'])} | "
            f"Tools: {_esc(t_data['tool_correctness_passed'])}/{_esc(t_data['total_cases'])} | "
            f"Fallbacks: {_esc(t_data.get('fallback_count', 0))} | "
            f"Avg Latency: {_esc(t_data.get('avg_latency_seconds', 0))}s | "
            f"GEval Avg: {_esc(geval_avg)}</h3>"
            f"<table><thead><tr><th>Metric</th><th>Passed / Applicable</th><th>N/A Excluded</th><th>Rate</th></tr></thead>"
            f"<tbody>{_render_metric_rows(t_data['stratified_metrics'])}</tbody></table>"
            f"<details style='margin-top:10px'><summary>Show all {_esc(t_data['total_cases'])} cases</summary>"
            f"<table><thead><tr><th>Case</th><th>Category</th><th>Grade</th><th>Tool</th><th>GEval</th><th>Fallback</th><th>Latency</th><th>Failure Reasons</th><th>Summary Snippet</th></tr></thead>"
            f"<tbody>{_render_case_rows(t_data['cases'])}</tbody></table></details>"
            f"</div>"
        )

    probe_html = ""
    if probe:
        probe_html = (
            f"<div class='probe'>"
            f"<strong>Live Snowflake Cloud Probe ({_esc(probe.get('case_id'))}):</strong> "
            f"status={_esc(probe.get('status'))} | "
            f"net_payout_cents={_esc(probe.get('net_payout_cents'))} | "
            f"citations={_esc(', '.join(probe.get('citations') or []))} | "
            f"fallback={_esc(probe.get('fallback_triggered'))} | "
            f"latency={_esc(probe.get('latency_seconds'))}s | "
            f"trace_id=<code>{_esc(probe.get('trace_id'))}</code>"
            f"</div>"
        )

    return (
        f"<section class='card'>"
        f"<h2>{_esc(title)} <span class='tag'>{_esc(data.get('run_kind', data.get('split')))}</span></h2>"
        f"<p class='meta'>Batch: <code>{_esc(data.get('batch_id'))}</code> | "
        f"Release: <code>{_esc(data.get('release_tag'))}</code> | "
        f"Backend: <code>{_esc(data.get('backend'))}</code> | "
        f"Model: <code>{_esc(data.get('model_label'))}</code> | "
        f"Live LLM: <code>{_esc(data.get('live_llm'))}</code> | "
        f"Snowflake rows logged: <code>{_esc(data.get('snowflake_rows_written'))}</code></p>"
        f"<table class='prov'><tbody>"
        f"<tr><th>Git Commit</th><td><code>{_esc(prov.get('git_commit'))}</code></td>"
        f"<th>Dataset Hash</th><td><code>{_esc((prov.get('dataset_hash') or '')[:16])}...</code></td></tr>"
        f"<tr><th>Lock Hash</th><td><code>{_esc((prov.get('lock_hash') or '')[:16])}...</code></td>"
        f"<th>Prompt Hash</th><td><code>{_esc((prov.get('prompt_hash') or '')[:16])}...</code></td></tr>"
        f"</tbody></table>"
        f"{probe_html}"
        f"{''.join(target_blocks)}"
        f"</section>"
    )


def render_w1_release_html(
    dev_report: Dict[str, Any],
    holdout_report: Dict[str, Any],
    output_path: str,
    notes: List[str],
) -> str:
    """Writes self-contained offline HTML release report and returns its path."""
    notes_html = "".join(f"<li>{_esc(item)}</li>" for item in notes)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>W1 Release Evaluation Report (w1-v1)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; line-height: 1.45; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 22px 26px; border-radius: 14px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 13px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 3px 10px rgba(15,23,42,.04); }}
  .subcard {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; margin-top: 14px; background: #fcfdff; }}
  h2 {{ margin: 0 0 8px; font-size: 18px; }}
  h3 {{ margin: 0 0 10px; font-size: 14px; color: #1e293b; }}
  .meta {{ font-size: 12px; color: #475569; margin: 0 0 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; color: #334155; }}
  .prov td, .prov th {{ font-size: 12px; }}
  .tag {{ background: #dbeafe; color: #1d4ed8; font-size: 11px; padding: 2px 8px; border-radius: 999px; vertical-align: middle; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 700; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .probe {{ background: #ecfdf5; border: 1px solid #a7f3d0; padding: 10px 12px; border-radius: 8px; font-size: 12px; margin: 10px 0; }}
  .warn {{ background: #fffbeb; border-left: 4px solid #d97706; padding: 12px 16px; border-radius: 8px; font-size: 13px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Trustworthy Agentic Claims Eval - Week 1 Release Report (w1-v1)</h1>
    <p>Synthetic data and illustrative deterministic math only. Not a legally binding coverage, denial, or payment decision.</p>
  </header>
  {_render_split_section("Holdout Blind Evaluation (12 Cases - First Run)", holdout_report)}
  {_render_split_section("Development Evaluation (12 Cases - Tuning Split)", dev_report)}
  <section class="card">
    <h2>Honest Limitations, Release Notes &amp; Non-Binding Disclaimer</h2>
    <div class="warn"><ul>{notes_html}</ul></div>
  </section>
</div>
</body>
</html>
"""
    abs_out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    with open(abs_out, "w", encoding="utf-8") as f:
        f.write(doc)
    return abs_out
