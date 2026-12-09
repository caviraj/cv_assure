"""Offline report exporters: an executive HTML dossier and SARIF 2.1.0.

The dossier is a single file with inline CSS and embedded PNG data URIs, so it can be
copied to an air-gapped workstation, opened in a browser, and printed to PDF without a
single network request.  SARIF is the machine-readable counterpart a CI/CD system consumes.
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
from typing import Any

from ..core.schemas import AssuranceReport, Disposition, Finding, Severity

_SEVERITY_RANK = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
_SARIF_LEVEL = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
}
_DISPOSITION_CLASS = {
    Disposition.ACCEPT: "accept",
    Disposition.REVIEW: "review",
    Disposition.QUARANTINE: "quarantine",
}


# ---------------------------------------------------------------------------
# text and image helpers
# ---------------------------------------------------------------------------
def _neutralise_urls(text: str) -> str:
    """Defang any URL-shaped text so the dossier contains no live external reference."""
    return re.sub(
        r"https?://",
        lambda match: match.group(0).replace("http", "hxxp"),
        text,
        flags=re.IGNORECASE,
    )


def _esc(value: Any) -> str:
    return html.escape(_neutralise_urls(str(value)), quote=True)


def _png_data_uri(image: Any, max_size: int = 128) -> str | None:
    try:
        from PIL import Image

        if image is None:
            return None
        array = image
        if hasattr(array, "convert"):
            pil = array
        else:
            import numpy as np

            pil = Image.fromarray(np.asarray(array, dtype=np.uint8))
        pil = pil.convert("RGB")
        pil.thumbnail((max_size, max_size))
        buffer = io.BytesIO()
        pil.save(buffer, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001 - visual evidence is best effort
        return None


def _heatmap_data_uri(image: Any, max_size: int = 128) -> str | None:
    try:
        import cv2
        import numpy as np

        array = np.asarray(image, dtype=np.uint8)
        if array.ndim == 3:
            gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        else:
            gray = array
        energy = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
        ceiling = float(np.percentile(energy, 99.0)) or 1.0
        normalised = np.clip(energy / ceiling, 0.0, 1.0)
        colour = cv2.applyColorMap((normalised * 255).astype(np.uint8), cv2.COLORMAP_JET)
        colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)
        return _png_data_uri(colour, max_size=max_size)
    except Exception:  # noqa: BLE001
        return None


def _load_rgb(dataset: Any, asset_id: str) -> Any:
    if dataset is None:
        return None
    try:
        return dataset.load_image(asset_id)
    except Exception:  # noqa: BLE001 - missing asset just omits the thumbnail
        return None


def _table(headers: list[str], rows: list[list[str]], css_class: str = "") -> str:
    head = "".join(f"<th>{_esc(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<table class="{_esc(css_class)}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def _bullet_list(items: list[str]) -> str:
    if not items:
        return '<p class="muted">None recorded.</p>'
    return "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in items) + "</ul>"


# ---------------------------------------------------------------------------
# HTML dossier
# ---------------------------------------------------------------------------
def _css() -> str:
    return """
    :root {
      --bg: #0d1117; --panel: #161b22; --panel-2: #1c2430; --line: #30363d;
      --text: #e6edf3; --muted: #8b949e; --accept: #2ea043; --review: #d29922;
      --quarantine: #da3633; --accent: #58a6ff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 32px; background: var(--bg); color: var(--text);
      font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    header { border-bottom: 1px solid var(--line); padding-bottom: 18px; margin-bottom: 24px; }
    h1 { margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }
    h2 { margin: 32px 0 12px; font-size: 18px; border-left: 3px solid var(--accent);
         padding-left: 10px; }
    .muted { color: var(--muted); }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    .grid { display: grid; gap: 16px; }
    .cols-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
            padding: 16px; }
    .seal { display: inline-block; padding: 14px 22px; border-radius: 10px;
            font-size: 24px; font-weight: 700; letter-spacing: 0.08em; }
    .seal.accept { background: rgba(46,160,67,0.15); color: var(--accept);
                   border: 1px solid var(--accept); }
    .seal.review { background: rgba(210,153,34,0.15); color: var(--review);
                   border: 1px solid var(--review); }
    .seal.quarantine { background: rgba(218,54,51,0.15); color: var(--quarantine);
                        border: 1px solid var(--quarantine); }
    .count { font-size: 30px; font-weight: 700; }
    .count.critical { color: var(--quarantine); }
    .count.high { color: #f0883e; }
    .count.medium { color: var(--review); }
    .count.low { color: var(--muted); }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line);
             vertical-align: top; }
    th { color: var(--muted); font-weight: 600; text-transform: uppercase; font-size: 11px;
         letter-spacing: 0.06em; }
    tr:hover td { background: var(--panel-2); }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
            font-weight: 700; letter-spacing: 0.04em; }
    .pill.CRITICAL { background: rgba(218,54,51,0.2); color: #ff7b72; }
    .pill.HIGH { background: rgba(240,136,62,0.2); color: #ffa657; }
    .pill.MEDIUM { background: rgba(210,153,34,0.2); color: #e3b341; }
    .pill.LOW { background: rgba(139,148,158,0.2); color: #8b949e; }
    .thumb { width: 96px; height: 96px; object-fit: cover; border-radius: 6px;
             border: 1px solid var(--line); background: #000; }
    .thumb + .thumb { margin-top: 6px; }
    .verdict-line { display: flex; gap: 24px; align-items: center; flex-wrap: wrap; }
    .kv { display: grid; grid-template-columns: 140px 1fr; gap: 6px 12px; }
    .kv dt { color: var(--muted); }
    .kv dd { margin: 0; }
    .ok { color: var(--accept); font-weight: 600; }
    .bad { color: var(--quarantine); font-weight: 600; }
    footer { margin-top: 40px; padding-top: 16px; border-top: 1px solid var(--line);
             color: var(--muted); font-size: 12px; }
    @media print {
      body { background: #fff; color: #111; padding: 0; }
      .card, table, .seal { break-inside: avoid; }
      .card { background: #fff; border-color: #bbb; }
      th { color: #333; }
      th, td { border-color: #ccc; }
      a { color: #111; text-decoration: none; }
    }
    """


def _signature_status(report: AssuranceReport) -> tuple[str, str]:
    if report.signature is None:
        return "unsigned", "bad"
    try:
        from .governance import verify_report_signature

        return ("verified", "ok") if verify_report_signature(report) else ("invalid", "bad")
    except Exception:  # noqa: BLE001
        return "unverifiable", "bad"


def _policy_section(report: AssuranceReport) -> str:
    evaluation = report.subject.get("policy_evaluation")
    if not isinstance(evaluation, dict):
        return '<p class="muted">No policy pack was evaluated for this report.</p>'

    violations = evaluation.get("violations") or []
    applied = evaluation.get("applied_waivers") or []
    expired = evaluation.get("expired_waivers") or []
    return (
        '<div class="kv">'
        f"<dt>Policy</dt><dd>{_esc(evaluation.get('policy_id'))} "
        f"v{_esc(evaluation.get('policy_version'))}</dd>"
        f"<dt>Policy SHA-256</dt><dd class=\"mono\">"
        f"{_esc(evaluation.get('policy_sha256'))}</dd>"
        f"<dt>Policy verdict</dt><dd>{_esc(evaluation.get('final_disposition'))}</dd>"
        "</div>"
        "<h3>Violations</h3>"
        + _bullet_list([str(item) for item in violations])
        + "<h3>Applied waivers</h3>"
        + _bullet_list([str(item) for item in applied])
        + "<h3>Expired waivers</h3>"
        + _bullet_list([str(item) for item in expired])
    )


def _finding_cell(finding: Finding, thumbnail: str | None, heatmap: str | None) -> str:
    images = ""
    if thumbnail:
        images += f'<img class="thumb" alt="asset thumbnail" src="{thumbnail}">'
    if heatmap:
        images += f'<img class="thumb" alt="trigger heatmap" src="{heatmap}">'
    return images or '<span class="muted">—</span>'


def render_html_report(
    report: AssuranceReport, dataset: Any | None = None
) -> str:
    """Render a single-file, print-ready executive dossier."""
    disposition = report.overall_disposition
    seal_class = _DISPOSITION_CLASS.get(disposition, "review")
    signature, signature_class = _signature_status(report)
    counts = report.severity_counts or {}
    dataset_info = report.subject.get("dataset") or {}
    model_info = report.subject.get("model") or {}

    ordered = sorted(
        report.findings,
        key=lambda finding: (
            _SEVERITY_RANK.get(finding.severity.value, 9),
            finding.asset_id,
            finding.category,
        ),
    )
    thumbnail_ids = {
        finding.asset_id
        for finding in ordered
        if finding.severity in (Severity.CRITICAL, Severity.HIGH)
    }
    thumbnail_ids = set(list(thumbnail_ids)[:20])

    rows: list[list[str]] = []
    for finding in ordered:
        thumbnail = heatmap = None
        if finding.asset_id in thumbnail_ids:
            rgb = _load_rgb(dataset, finding.asset_id)
            if rgb is not None:
                thumbnail = _png_data_uri(rgb)
                if "trigger" in finding.category:
                    heatmap = _heatmap_data_uri(rgb)
        rows.append(
            [
                f'<span class="pill {_esc(finding.severity.value)}">'
                + f"{_esc(finding.severity.value)}</span>",
                f'<span class="mono">{_esc(finding.asset_id)}</span>',
                _esc(finding.category),
                _esc(finding.module),
                f"{finding.confidence:.2f}",
                _esc(finding.reason),
                _finding_cell(finding, thumbnail, heatmap),
            ]
        )

    module_rows = [
        [
            _esc(summary.module),
            _esc(summary.status),
            _esc(summary.access_mode.value if summary.access_mode else "—"),
            f"{summary.confidence:.2f}",
            str(len(summary.checks_executed)),
            str(len(summary.checks_unavailable)),
            _esc("; ".join(summary.notes) or "—"),
        ]
        for summary in report.module_summaries
    ]

    source_rows = [
        [
            f'<span class="mono">{_esc(risk.source_key)}</span>',
            str(risk.sample_count),
            str(risk.flagged_count),
            f"{risk.flag_ratio:.3f}",
            f"{risk.risk_score:.1f}",
            _esc(risk.recommended_disposition.value),
        ]
        for risk in sorted(report.source_risks, key=lambda item: -item.risk_score)
    ]

    coverage = report.coverage
    coverage_html = (
        "<h3>Supported attacks</h3>"
        + _bullet_list(coverage.supported_attacks)
        + "<h3>Unsupported or limited</h3>"
        + _bullet_list(coverage.unsupported_attacks)
        + "<h3>Assumptions</h3>"
        + _bullet_list(coverage.assumptions)
        + "<h3>Limitations</h3>"
        + _bullet_list(coverage.limitations)
        if coverage is not None
        else '<p class="muted">No coverage statement was attached to this report.</p>'
    )

    audit = report.audit
    audit_html = (
        '<div class="kv">'
        f"<dt>Log</dt><dd class=\"mono\">{_esc(audit.log_path)}</dd>"
        f"<dt>Entries</dt><dd>{audit.entries}</dd>"
        f"<dt>Chain verified</dt><dd>"
        f"{'<span class=\"ok\">yes</span>' if audit.chain_verified else '<span class=\"bad\">no</span>'}"
        "</dd>"
        f"<dt>First bad entry</dt><dd>{_esc(audit.first_bad_entry)}</dd>"
        "</div><h3>Notes</h3>"
        + _bullet_list(audit.notes)
        if audit is not None
        else '<p class="muted">No audit log was attached to this report.</p>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cv-assure dossier · {_esc(report.report_id)}</title>
<style>{_css()}</style>
</head>
<body>
<header>
  <h1>cv-assure assurance dossier</h1>
  <p class="muted">Offline executive sign-off · report <span class="mono">{_esc(report.report_id)}</span>
     · generated {_esc(report.generated_at_utc)} · tool {_esc(report.tool_version)}</p>
</header>

<section>
  <div class="verdict-line">
    <div class="seal {seal_class}">{_esc(disposition.value)}</div>
    <div class="card" style="flex:1">
      <div class="kv">
        <dt>Report signature</dt><dd><span class="{signature_class}">{_esc(signature)}</span></dd>
        <dt>Access mode</dt><dd>{_esc(report.access_mode.value)}</dd>
        <dt>Dataset</dt><dd>{_esc(dataset_info.get('format', '—'))} ·
          {_esc(dataset_info.get('samples', '—'))} samples</dd>
        <dt>Model SHA-256</dt><dd class="mono">{_esc((model_info or {}).get('sha256') or '—')}</dd>
      </div>
    </div>
  </div>
</section>

<section>
  <h2>Severity counts</h2>
  <div class="grid cols-4">
    <div class="card"><div class="muted">Critical</div>
      <div class="count critical">{counts.get('CRITICAL', 0)}</div></div>
    <div class="card"><div class="muted">High</div>
      <div class="count high">{counts.get('HIGH', 0)}</div></div>
    <div class="card"><div class="muted">Medium</div>
      <div class="count medium">{counts.get('MEDIUM', 0)}</div></div>
    <div class="card"><div class="muted">Low</div>
      <div class="count low">{counts.get('LOW', 0)}</div></div>
  </div>
</section>

<section>
  <h2>Policy evaluation</h2>
  <div class="card">{_policy_section(report)}</div>
</section>

<section>
  <h2>Module health</h2>
  {_table(['Module', 'Status', 'Access', 'Confidence', 'Checks run', 'Unavailable', 'Notes'], module_rows, 'modules')}
</section>

<section>
  <h2>Source risk</h2>
  {_table(['Source', 'Samples', 'Flagged', 'Flag ratio', 'Risk score', 'Disposition'], source_rows, 'sources')}
</section>

<section>
  <h2>Findings</h2>
  {_table(['Severity', 'Asset', 'Category', 'Module', 'Confidence', 'Reason', 'Evidence'], rows, 'findings')}
</section>

<section>
  <h2>Audit chain</h2>
  <div class="card">{audit_html}</div>
</section>

<section>
  <h2>Coverage and limitations</h2>
  <div class="card">{coverage_html}</div>
</section>

<footer>
  Generated by cv-assure {_esc(report.tool_version)}. This dossier is self-contained:
  no external stylesheets, scripts, fonts or images are referenced.
</footer>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# SARIF 2.1.0
# ---------------------------------------------------------------------------
def render_sarif_report(report: AssuranceReport) -> dict[str, Any]:
    """Map the report to SARIF 2.1.0 for CI/CD ingestion."""
    ordered = sorted(
        report.findings,
        key=lambda finding: (
            _SEVERITY_RANK.get(finding.severity.value, 9),
            finding.asset_id,
            finding.category,
        ),
    )

    rules: list[dict[str, Any]] = []
    rule_index: dict[str, int] = {}
    for finding in ordered:
        if finding.category in rule_index:
            continue
        rule_index[finding.category] = len(rules)
        rules.append(
            {
                "id": finding.category,
                "name": finding.category.replace(".", "_"),
                "shortDescription": {"text": finding.category},
                "fullDescription": {
                    "text": f"cv-assure {finding.module} check: {finding.category}"
                },
                "properties": {"module": finding.module, "tags": [finding.module]},
            }
        )

    results: list[dict[str, Any]] = []
    for finding in ordered:
        evidence = json.loads(json.dumps(finding.evidence, default=str))
        results.append(
            {
                "ruleId": finding.category,
                "ruleIndex": rule_index[finding.category],
                "level": _SARIF_LEVEL.get(finding.severity, "note"),
                "message": {
                    "text": f"{finding.asset_id}: {finding.reason}"
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": finding.asset_id},
                            "region": {"startLine": 1},
                        }
                    }
                ],
                "properties": {
                    "severity": finding.severity.value,
                    "confidence": finding.confidence,
                    "module": finding.module,
                    "recommended_disposition": finding.recommended_disposition.value,
                    "evidence": evidence,
                },
            }
        )

    return {
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "cv-assure",
                        "version": report.tool_version,
                        "rules": rules,
                    }
                },
                "results": results,
                "properties": {
                    "report_id": report.report_id,
                    "generated_at_utc": report.generated_at_utc,
                    "overall_disposition": report.overall_disposition.value,
                    "access_mode": report.access_mode.value,
                },
            }
        ],
    }


__all__ = ["render_html_report", "render_sarif_report"]
