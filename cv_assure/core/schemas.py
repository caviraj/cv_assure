"""Foundational data contracts for the assurance framework.

Every module in ``cv_assure.modules`` speaks these models and nothing else. Treat
``canonical_json``/``digest_bytes`` as the single canonicalisation routine: signing and
hash chaining both depend on byte-for-byte stability.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1"
TOOL_VERSION = "0.1.0"

CHUNK = 1 << 20


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Disposition(str, Enum):
    ACCEPT = "ACCEPT"
    REVIEW = "REVIEW"
    QUARANTINE = "QUARANTINE"


class AccessLevel(str, Enum):
    WHITE_BOX = "white_box"
    BLACK_BOX = "black_box"


class SampleRecord(BaseModel):
    """One image plus whatever provenance the dataset metadata gives us."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    image_path: str
    labels: list[int] = Field(default_factory=list)
    bboxes: list[list[float]] = Field(default_factory=list)
    contributor_id: str | None = None
    batch_id: str | None = None
    source_id: str | None = None

    @property
    def has_provenance(self) -> bool:
        return any((self.contributor_id, self.batch_id, self.source_id))


class Finding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    asset_id: str
    category: str
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    recommended_disposition: Disposition = Disposition.REVIEW
    # Not in the minimum contract, but the dashboard filters on it.
    module: str = "core"

    @property
    def is_blocking(self) -> bool:
        return self.severity in (Severity.HIGH, Severity.CRITICAL)


class SourceRiskAssessment(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    source_key: str
    source_type: Literal["contributor", "batch", "source"]
    sample_count: int
    flagged_count: int
    flag_ratio: float = Field(validation_alias=AliasChoices("flag_ratio", "flagged_ratio"))
    risk_score: float = Field(ge=0.0, le=100.0)
    severity_counts: dict[str, int] = Field(default_factory=dict)
    systematic: bool = False
    top_categories: list[str] = Field(default_factory=list)
    recommended_disposition: Disposition = Disposition.REVIEW

    @model_validator(mode="before")
    @classmethod
    def _accept_prd_shape(cls, data: Any) -> Any:
        """Bridge the PRD §7.1 source-risk object back to the internal shape."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "source_key" not in data and "source_id" in data:
            source_type = str(data.get("source_type") or "source")
            data["source_key"] = f"{source_type}:{data['source_id']}"
        percent = data.pop("risk_score_percent", None)
        prd_shape = "source_id" in data or "flagged_ratio" in data
        if percent is not None:
            data["risk_score"] = percent
        elif prd_shape and isinstance(data.get("risk_score"), (int, float)) and data["risk_score"] <= 1.0:
            data["risk_score"] = float(data["risk_score"]) * 100.0
        return data


class ModuleSummary(BaseModel):
    """What a module actually managed to check, and what it could not."""

    model_config = ConfigDict(extra="ignore")

    module: str
    status: Literal["ok", "partial", "unavailable", "error"] = "ok"
    access_mode: AccessLevel | None = None
    checks_executed: list[str] = Field(default_factory=list)
    checks_unavailable: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class InferenceEnvelope(BaseModel):
    """A signed record of one inference. Signature-critical: unknown fields are rejected.

    Field names follow PRD §7.2 through validation aliases while the canonical serialisation
    keeps the hash-stable internal names.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    sequence_id: int = Field(ge=0)
    timestamp: str = Field(validation_alias=AliasChoices("timestamp", "utc_timestamp"))
    image_sha256: str = Field(validation_alias=AliasChoices("image_sha256", "input_sha256"))
    model_sha256: str
    config_sha256: str
    output_sha256: str = ""
    nonce: str
    prev_record_hash: str
    payload: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("payload", "output_payload"),
    )
    signature: str = Field(
        default="", validation_alias=AliasChoices("signature", "signature_ed25519")
    )
    public_key: str = ""

    @property
    def utc_timestamp(self) -> str:
        return self.timestamp

    @property
    def input_sha256(self) -> str:
        return self.image_sha256

    @property
    def output_payload(self) -> dict[str, Any]:
        return self.payload

    @property
    def signature_ed25519(self) -> str:
        return self.signature

    def to_prd_dict(self) -> dict[str, Any]:
        """PRD §7.2 ``inference_record.json`` view (the signed body is unchanged)."""
        return {
            "sequence_id": self.sequence_id,
            "utc_timestamp": self.timestamp,
            "nonce": self.nonce,
            "input_sha256": self.image_sha256,
            "model_sha256": self.model_sha256,
            "config_sha256": self.config_sha256,
            "output_sha256": self.output_sha256,
            "output_payload": self.payload,
            "prev_record_hash": self.prev_record_hash,
            "signature_ed25519": self.signature,
            "public_key": self.public_key,
        }

    def signable_bytes(self) -> bytes:
        return canonical_json(self.model_dump(mode="json", exclude={"signature", "public_key"}))

    def record_hash(self) -> str:
        """Hash of the signed content plus its signature. This is what chains records."""
        data = self.model_dump(mode="json", exclude={"prev_record_hash"})
        return digest_bytes(canonical_json(data))


class AuditEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_id: int = Field(ge=0)
    timestamp: str
    action: str
    payload: dict[str, Any] = Field(default_factory=dict)
    prev_entry_hash: str
    entry_hash: str = ""
    signature_ed25519: str = ""
    public_key: str = ""

    def compute_hash(self) -> str:
        data = self.model_dump(
            mode="json", exclude={"entry_hash", "signature_ed25519", "public_key"}
        )
        return digest_bytes(canonical_json(data))

    def signable_bytes(self) -> bytes:
        data = self.model_dump(mode="json", exclude={"signature_ed25519", "public_key"})
        return canonical_json(data)


class CoverageStatement(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    generated_at: str
    supported_attacks: list[str] = Field(default_factory=list)
    unsupported_attacks: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("unsupported_attacks", "unsupported_or_limited"),
    )
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    access_mode: AccessLevel | None = None


class AuditRef(BaseModel):
    model_config = ConfigDict(extra="ignore")

    log_path: str
    entries: int = 0
    chain_verified: bool | None = None
    first_bad_entry: int | None = None
    notes: list[str] = Field(default_factory=list)


class ReportSignature(BaseModel):
    model_config = ConfigDict(extra="ignore")

    algorithm: Literal["ed25519"] = "ed25519"
    public_key: str
    signature: str


class AssuranceReport(BaseModel):
    """Assurance report (PRD §7.1).

    Validation accepts both the PRD key names and the internal names so old and new reports
    load unchanged; ``to_json`` writes the PRD §7.1 contract.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    schema_version: str = SCHEMA_VERSION
    run_id: str = Field(validation_alias=AliasChoices("run_id", "report_id"))
    created_at: str = Field(
        validation_alias=AliasChoices("created_at", "generated_at_utc")
    )
    tool_version: str = TOOL_VERSION
    subject: dict[str, Any] = Field(default_factory=dict)
    access_mode: AccessLevel = AccessLevel.WHITE_BOX
    findings: list[Finding] = Field(default_factory=list)
    module_summaries: list[ModuleSummary] = Field(default_factory=list)
    source_risks: list[SourceRiskAssessment] = Field(
        default_factory=list,
        validation_alias=AliasChoices("source_risks", "source_risk_assessments"),
    )
    severity_counts: dict[str, int] = Field(default_factory=dict)
    overall_disposition: Disposition = Disposition.ACCEPT
    coverage: CoverageStatement | None = Field(
        default=None,
        validation_alias=AliasChoices("coverage", "coverage_and_limitations"),
    )
    audit: AuditRef | None = None
    signature: ReportSignature | None = None

    @property
    def report_id(self) -> str:
        return self.run_id

    @property
    def generated_at_utc(self) -> str:
        return self.created_at

    @property
    def source_risk_assessments(self) -> list[SourceRiskAssessment]:
        return self.source_risks

    @property
    def coverage_and_limitations(self) -> CoverageStatement | None:
        return self.coverage

    def prd_summary(self) -> dict[str, Any]:
        dataset = self.subject.get("dataset") or {}
        model = self.subject.get("model") or {}
        high = int(self.severity_counts.get("HIGH", 0)) + int(
            self.severity_counts.get("CRITICAL", 0)
        )
        risky = sorted(
            (risk for risk in self.source_risks if risk.risk_score >= 60.0),
            key=lambda risk: -risk.risk_score,
        )
        return {
            "total_assets_scanned": int(dataset.get("samples") or 0),
            "high_severity_flags": high,
            "risky_sources": [risk.source_key.split(":", 1)[-1] for risk in risky[:32]],
            "module_count": len(self.module_summaries),
            "model_sha256": model.get("sha256") if isinstance(model, dict) else None,
        }

    def prd_source_risks(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for risk in self.source_risks:
            out.append(
                {
                    "source_id": risk.source_key.split(":", 1)[-1],
                    "source_type": risk.source_type,
                    "sample_count": risk.sample_count,
                    "flagged_count": risk.flagged_count,
                    "flagged_ratio": risk.flag_ratio,
                    "risk_score": round(risk.risk_score / 100.0, 4),
                    "risk_score_percent": risk.risk_score,
                    "recommended_disposition": risk.recommended_disposition.value,
                    "severity_counts": risk.severity_counts,
                    "systematic": risk.systematic,
                    "top_categories": risk.top_categories,
                }
            )
        return out

    def recount(self) -> AssuranceReport:
        counts = {s.value: 0 for s in Severity}
        for f in self.findings:
            counts[f.severity.value] += 1
        self.severity_counts = counts
        return self

    def report_digest(self) -> str:
        data = self.model_dump(mode="json", exclude={"signature"})
        return digest_bytes(canonical_json(data))

    def to_json(self, indent: int = 2) -> str:
        data = self.model_dump(mode="json")
        data["report_id"] = data.pop("run_id")
        data["generated_at_utc"] = data.pop("created_at")
        data["summary"] = self.prd_summary()
        data["source_risk_assessments"] = self.prd_source_risks()
        data.pop("source_risks", None)
        if self.coverage is not None:
            coverage = data.pop("coverage")
            coverage["unsupported_or_limited"] = coverage.pop("unsupported_attacks")
            data["coverage_and_limitations"] = coverage
        else:
            data.pop("coverage", None)
        return json.dumps(data, indent=indent, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> AssuranceReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def utcnow() -> str:
    """Timezone-aware UTC ISO-8601 with a trailing ``Z`` replaced by ``+00:00`` stability."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8.

    Hashing and signing must never depend on dict insertion order or on the default
    ``json.dumps`` separators, so both go through here.
    """
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_text(text: str) -> str:
    return digest_bytes(text.encode("utf-8"))


def digest_file(path: str | Path, chunk: int = CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


GENESIS_HASH = "0" * 64


__all__ = [
    "AccessLevel",
    "AuditEntry",
    "AuditRef",
    "AssuranceReport",
    "CHUNK",
    "CoverageStatement",
    "Disposition",
    "Finding",
    "GENESIS_HASH",
    "InferenceEnvelope",
    "ModuleSummary",
    "ReportSignature",
    "SCHEMA_VERSION",
    "SampleRecord",
    "Severity",
    "SourceRiskAssessment",
    "TOOL_VERSION",
    "canonical_json",
    "digest_bytes",
    "digest_file",
    "digest_text",
    "utcnow",
]
