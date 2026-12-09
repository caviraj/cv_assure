"""Multi-run assurance diff and regression gate.

Continuous air-gapped MLOps needs an answer to one question per scan: *is this worse than
the last accepted baseline?*  This module compares two signed reports, identifies findings
that appeared or disappeared, and returns an exit code a pipeline can gate on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.schemas import AssuranceReport, Disposition, Finding

_RANK = {Disposition.ACCEPT: 0, Disposition.REVIEW: 1, Disposition.QUARANTINE: 2}
_SEVERITIES = ("CRITICAL", "HIGH", "MEDIUM", "LOW")


def _key(finding: Finding) -> tuple[str, str]:
    return (finding.asset_id, finding.category)


def _finding_dict(finding: Finding) -> dict[str, Any]:
    return {
        "asset_id": finding.asset_id,
        "category": finding.category,
        "severity": finding.severity.value,
        "module": finding.module,
        "confidence": finding.confidence,
        "reason": finding.reason,
        "recommended_disposition": finding.recommended_disposition.value,
    }


def diff_reports(baseline: AssuranceReport, current: AssuranceReport) -> dict[str, Any]:
    """Compare ``current`` against ``baseline`` and describe the change."""
    baseline_keys = {_key(finding) for finding in baseline.findings}
    current_keys = {_key(finding) for finding in current.findings}

    new_findings = [
        finding for finding in current.findings if _key(finding) not in baseline_keys
    ]
    resolved_findings = [
        finding for finding in baseline.findings if _key(finding) not in current_keys
    ]

    severity_delta = {
        severity: int(current.severity_counts.get(severity, 0))
        - int(baseline.severity_counts.get(severity, 0))
        for severity in _SEVERITIES
    }

    baseline_scores = {risk.source_key: risk.risk_score for risk in baseline.source_risks}
    current_scores = {risk.source_key: risk.risk_score for risk in current.source_risks}
    source_risk_deltas = []
    for source_key in sorted(set(baseline_scores) | set(current_scores)):
        before = float(baseline_scores.get(source_key, 0.0))
        after = float(current_scores.get(source_key, 0.0))
        source_risk_deltas.append(
            {
                "source_key": source_key,
                "baseline_score": round(before, 4),
                "current_score": round(after, 4),
                "delta": round(after - before, 4),
            }
        )
    source_risk_deltas.sort(key=lambda item: abs(item["delta"]), reverse=True)

    regressed = _RANK[current.overall_disposition] > _RANK[baseline.overall_disposition]
    new_critical = sum(1 for finding in new_findings if finding.severity.value == "CRITICAL")
    new_high = sum(1 for finding in new_findings if finding.severity.value == "HIGH")
    new_medium = sum(1 for finding in new_findings if finding.severity.value == "MEDIUM")

    return {
        "baseline_report_id": baseline.report_id,
        "current_report_id": current.report_id,
        "baseline_disposition": baseline.overall_disposition.value,
        "current_disposition": current.overall_disposition.value,
        "disposition_transition": (
            f"{baseline.overall_disposition.value} -> {current.overall_disposition.value}"
        ),
        "regressed": regressed,
        "severity_delta": severity_delta,
        "new_findings": [_finding_dict(finding) for finding in new_findings],
        "resolved_findings": [_finding_dict(finding) for finding in resolved_findings],
        "source_risk_deltas": source_risk_deltas,
        "new_critical": new_critical,
        "new_high": new_high,
        "new_medium": new_medium,
    }


def diff_exit_code(result: dict[str, Any]) -> int:
    """2 = quarantine regression or new critical; 1 = review regression or new high/medium."""
    current = result.get("current_disposition")
    regressed = bool(result.get("regressed"))
    if (regressed and current == Disposition.QUARANTINE.value) or result.get("new_critical", 0):
        return 2
    if (regressed and current == Disposition.REVIEW.value) or result.get("new_high", 0) or result.get(
        "new_medium", 0
    ):
        return 1
    return 0


def write_diff(result: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return destination


__all__ = ["diff_exit_code", "diff_reports", "write_diff"]
