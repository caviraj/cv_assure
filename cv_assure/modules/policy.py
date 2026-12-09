"""Declarative policy-as-code gatekeeper.

Hardcoded severity-to-disposition rules cannot express a deployment's risk appetite.  A
policy pack declares the maximum tolerated counts, the categories that are always fatal,
the modules that must have run, and time-boxed waivers with an approver.  Evaluation is
pure: it reads a report, applies active waivers, and returns a new disposition plus the
list of violations that drove it.

Everything is local and deterministic.  A policy file is YAML or JSON; its SHA-256 is
recorded in the evaluation so a remediation manifest or dossier can prove which policy was
enforced.
"""

from __future__ import annotations

import fnmatch
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..core.schemas import (
    AssuranceReport,
    Disposition,
    Finding,
    Severity,
    canonical_json,
    digest_bytes,
    utcnow,
)

POLICY_MODULE = "policy"
WAIVER_EXPIRED_CATEGORY = "policy.waiver_expired"

_RANK = {Disposition.ACCEPT: 0, Disposition.REVIEW: 1, Disposition.QUARANTINE: 2}


class PolicyError(ValueError):
    """Raised when a policy document cannot be parsed or validated."""


class PolicyWaiver(BaseModel):
    """A time-boxed exception for one asset/category pair."""

    model_config = ConfigDict(extra="ignore")

    asset_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    reason: str = ""
    approved_by: str = ""
    # ``None`` means the waiver never expires; an ISO-8601 UTC timestamp otherwise.
    expires_at_utc: str | None = None


class PolicyConfig(BaseModel):
    """A production policy pack."""

    model_config = ConfigDict(extra="ignore")

    policy_id: str = "default"
    version: str = "1.0"
    max_critical: int = Field(default=0, ge=0)
    max_high: int = Field(default=0, ge=0)
    max_medium: int = Field(default=5, ge=0)
    max_source_risk_score: float = Field(default=50.0, ge=0.0, le=100.0)
    blocked_categories: list[str] = Field(default_factory=list)
    required_modules: list[str] = Field(default_factory=list)
    fail_closed: bool = True
    waivers: list[PolicyWaiver] = Field(default_factory=list)

    def sha256(self) -> str:
        """Stable digest of the policy document (waivers included)."""
        return digest_bytes(canonical_json(self.model_dump(mode="json")))


class PolicyEvaluationResult(BaseModel):
    """Outcome of applying one policy to one report."""

    model_config = ConfigDict(extra="ignore")

    policy_id: str
    policy_version: str
    policy_sha256: str
    final_disposition: Disposition
    violations: list[str] = Field(default_factory=list)
    applied_waivers: list[str] = Field(default_factory=list)
    expired_waivers: list[str] = Field(default_factory=list)
    # Expired waivers become MEDIUM findings the caller must fold into the report.
    policy_findings: list[Finding] = Field(default_factory=list)
    severity_counts: dict[str, int] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# parsing helpers
# ---------------------------------------------------------------------------
def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _escalate(current: Disposition, target: Disposition) -> Disposition:
    return target if _RANK[target] > _RANK[current] else current


def _matches(pattern: str, value: str) -> bool:
    if pattern == "*" or pattern == value:
        return True
    # Allow simple globs such as ``trigger_*`` without adding a dependency.
    return ("*" in pattern or "?" in pattern) and fnmatch.fnmatchcase(value, pattern)


def _waiver_key(waiver: PolicyWaiver) -> str:
    return f"{waiver.asset_id}:{waiver.category}"


def _waiver_matches(waiver: PolicyWaiver, finding: Finding) -> bool:
    return _matches(waiver.asset_id, finding.asset_id) and _matches(
        waiver.category, finding.category
    )


# ---------------------------------------------------------------------------
# load / validate
# ---------------------------------------------------------------------------
def load_policy(path: str | Path) -> PolicyConfig:
    """Load a YAML or JSON policy pack. Raises :class:`PolicyError` on bad input."""
    p = Path(path)
    if not p.is_file():
        raise PolicyError(f"policy file not found: {p}")
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"cannot read policy file: {exc}") from exc

    try:
        if p.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            raw = yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise PolicyError(f"policy is not valid {p.suffix or 'YAML'}: {exc}") from exc

    if not isinstance(raw, dict):
        raise PolicyError("policy document must be a mapping at the top level")
    try:
        return PolicyConfig.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError is not a PolicyError
        raise PolicyError(f"policy schema validation failed: {exc}") from exc


def validate_policy(path: str | Path) -> tuple[PolicyConfig, list[str]]:
    """Validate a policy and return ``(config, problems)``.

    ``problems`` is empty for a usable policy.  Expired waivers are reported here so the
    CLI can fail a deployment pipeline that still references them.
    """
    policy = load_policy(path)
    problems: list[str] = []
    now = datetime.now(timezone.utc)

    seen: set[str] = set()
    for waiver in policy.waivers:
        key = _waiver_key(waiver)
        if key in seen:
            problems.append(f"duplicate waiver: {key}")
        seen.add(key)

        if waiver.expires_at_utc:
            expiry = _parse_timestamp(waiver.expires_at_utc)
            if expiry is None:
                problems.append(
                    f"waiver {key} has an unparseable expires_at_utc: "
                    f"{waiver.expires_at_utc!r}"
                )
            elif expiry <= now:
                problems.append(
                    f"waiver {key} expired at {waiver.expires_at_utc} "
                    f"(approved by {waiver.approved_by or 'unknown'})"
                )
    return policy, problems


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def evaluate_policy(
    report: AssuranceReport, policy: PolicyConfig
) -> PolicyEvaluationResult:
    """Apply ``policy`` to ``report`` and return the final disposition.

    Active waivers suppress the matching findings.  Expired (or malformed) waivers do not
    suppress anything and produce one ``policy.waiver_expired`` MEDIUM finding each.
    """
    now = datetime.now(timezone.utc)
    active: list[PolicyWaiver] = []
    expired: list[PolicyWaiver] = []

    for waiver in policy.waivers:
        if not waiver.expires_at_utc:
            active.append(waiver)
            continue
        expiry = _parse_timestamp(waiver.expires_at_utc)
        if expiry is None or expiry <= now:
            expired.append(waiver)
        else:
            active.append(waiver)

    effective: list[Finding] = []
    applied: list[str] = []
    for finding in report.findings:
        match = next((w for w in active if _waiver_matches(w, finding)), None)
        if match is not None:
            key = _waiver_key(match)
            if key not in applied:
                applied.append(key)
            continue
        effective.append(finding)

    policy_findings: list[Finding] = []
    for waiver in expired:
        key = _waiver_key(waiver)
        policy_findings.append(
            Finding(
                asset_id=waiver.asset_id,
                category=WAIVER_EXPIRED_CATEGORY,
                severity=Severity.MEDIUM,
                confidence=1.0,
                reason=(
                    f"waiver for category {waiver.category!r} expired at "
                    f"{waiver.expires_at_utc}; the finding is no longer waived."
                ),
                evidence={
                    "waiver": key,
                    "category": waiver.category,
                    "approved_by": waiver.approved_by,
                    "expires_at_utc": waiver.expires_at_utc,
                    "evaluated_at_utc": utcnow(),
                },
                recommended_disposition=Disposition.REVIEW,
                module=POLICY_MODULE,
            )
        )

    counted = effective + policy_findings
    counts = {severity.value: 0 for severity in Severity}
    for finding in counted:
        counts[finding.severity.value] += 1

    violations: list[str] = []
    final = Disposition.ACCEPT

    # 1. Severity budgets.
    if counts["CRITICAL"] > policy.max_critical:
        violations.append(
            f"critical_findings: {counts['CRITICAL']} > max_critical {policy.max_critical}"
        )
        final = _escalate(final, Disposition.QUARANTINE)
    if counts["HIGH"] > policy.max_high:
        violations.append(f"high_findings: {counts['HIGH']} > max_high {policy.max_high}")
        final = _escalate(final, Disposition.QUARANTINE)
    if counts["MEDIUM"] > policy.max_medium:
        violations.append(
            f"medium_findings: {counts['MEDIUM']} > max_medium {policy.max_medium}"
        )
        final = _escalate(final, Disposition.REVIEW)

    # 2. Categories that are always fatal.
    blocked: list[str] = []
    for finding in effective:
        if any(
            _matches(pattern, finding.category) for pattern in policy.blocked_categories
        ) and finding.category not in blocked:
            blocked.append(finding.category)
    if blocked:
        violations.append("blocked_categories: " + ", ".join(sorted(blocked)))
        final = _escalate(final, Disposition.QUARANTINE)

    # 3. Required modules must actually have run.
    status_by_module = {summary.module: summary.status for summary in report.module_summaries}
    failed_modules: list[str] = []
    for module in policy.required_modules:
        status = status_by_module.get(module)
        if status is None:
            failed_modules.append(f"{module} (not reported)")
        elif status in ("error", "unavailable"):
            failed_modules.append(f"{module} ({status})")
    if failed_modules:
        violations.append("required_modules: " + ", ".join(failed_modules))
        final = _escalate(
            final, Disposition.QUARANTINE if policy.fail_closed else Disposition.REVIEW
        )

    # 4. Source-risk ceiling.
    over_risk = [
        risk for risk in report.source_risks if risk.risk_score > policy.max_source_risk_score
    ]
    if over_risk:
        detail = ", ".join(
            f"{risk.source_key}={risk.risk_score:.1f}" for risk in over_risk[:8]
        )
        violations.append(
            f"source_risk: {detail} > max_source_risk_score "
            f"{policy.max_source_risk_score:.1f}"
        )
        final = _escalate(final, Disposition.REVIEW)

    return PolicyEvaluationResult(
        policy_id=policy.policy_id,
        policy_version=policy.version,
        policy_sha256=policy.sha256(),
        final_disposition=final,
        violations=violations,
        applied_waivers=applied,
        expired_waivers=[_waiver_key(waiver) for waiver in expired],
        policy_findings=policy_findings,
        severity_counts=counts,
    )


__all__ = [
    "POLICY_MODULE",
    "WAIVER_EXPIRED_CATEGORY",
    "PolicyConfig",
    "PolicyError",
    "PolicyEvaluationResult",
    "PolicyWaiver",
    "evaluate_policy",
    "load_policy",
    "validate_policy",
]
