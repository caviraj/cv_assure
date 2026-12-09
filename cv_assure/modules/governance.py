"""Tamper-evident governance: audit trail, verification and assurance reports.

The audit log is an append-only ``.jsonl`` file.  Each line is a canonical-JSON
``AuditEntry`` whose ``entry_hash`` is chained through ``prev_entry_hash`` and whose body is
signed with Ed25519.  A small signed *head anchor* (``<log>.head``) records the expected
entry count and last hash.  The anchor is what makes deletion of the newest audit line
detectable; without it, truncating a perfectly valid suffix is indistinguishable from the
log having always been that short.

Everything that is signed or hashed goes through ``schemas.canonical_json`` /
``schemas.digest_bytes``.  Verification never raises on tampered input: it returns
``CRITICAL``/``QUARANTINE`` findings.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from ..core.schemas import (
    GENESIS_HASH,
    AccessLevel,
    AssuranceReport,
    AuditEntry,
    AuditRef,
    CoverageStatement,
    Disposition,
    Finding,
    ModuleSummary,
    ReportSignature,
    Severity,
    SourceRiskAssessment,
    canonical_json,
    digest_bytes,
    utcnow,
)
from .provenance import (
    load_private_key,
    load_public_key,
    public_key_b64 as _public_key_b64,
)

__all__ = [
    "AuditLogger",
    "AssuranceReportBuilder",
    "verify_audit_log",
    "verify_report_signature",
]

_MODULE = "governance"
_CRITICAL = Severity.CRITICAL
_QUARANTINE = Disposition.QUARANTINE
_HEAD_SUFFIX = ".head"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    compact = "".join(text.split())
    return base64.b64decode(compact + ("=" * ((-len(compact)) % 4)), validate=True)


def _raw_public(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _head_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_name(p.name + _HEAD_SUFFIX)


def _finding(
    asset_id: str,
    category: str,
    reason: str,
    *,
    evidence: dict[str, Any] | None = None,
    confidence: float = 1.0,
    severity: Severity = _CRITICAL,
    module: str = _MODULE,
) -> Finding:
    return Finding(
        asset_id=asset_id,
        category=category,
        severity=severity,
        confidence=confidence,
        reason=reason,
        evidence=evidence or {},
        recommended_disposition=(
            _QUARANTINE if severity in (Severity.HIGH, Severity.CRITICAL) else Disposition.REVIEW
        ),
        module=module,
    )


def _read_lines(path: Path) -> tuple[list[str] | None, str | None]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, f"cannot read audit log: {exc}"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, f"audit log is not valid UTF-8: {exc}"
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines, None


def _same_key(a: Ed25519PublicKey, b: Ed25519PublicKey) -> bool:
    return _raw_public(a) == _raw_public(b)


# ---------------------------------------------------------------------------
# signed head anchor
# ---------------------------------------------------------------------------
def _anchor_body(
    entries: int,
    last_entry_hash: str,
    last_entry_id: int | None,
    public_b64: str,
) -> dict[str, Any]:
    return {
        "entries": int(entries),
        "last_entry_hash": last_entry_hash,
        "last_entry_id": last_entry_id,
        "public_key": public_b64,
        "updated_at": utcnow(),
    }


def _write_anchor(
    path: Path,
    entries: int,
    last_entry_hash: str,
    last_entry_id: int | None,
    private_key: Ed25519PrivateKey,
) -> None:
    body = _anchor_body(
        entries, last_entry_hash, last_entry_id, _public_key_b64(private_key.public_key())
    )
    anchor = dict(body)
    anchor["signature"] = _b64(private_key.sign(canonical_json(body)))

    head = _head_path(path)
    head.parent.mkdir(parents=True, exist_ok=True)
    tmp = head.with_name(head.name + f".tmp-{os.getpid()}")
    tmp.write_bytes(canonical_json(anchor) + b"\n")
    with open(tmp, "r+b") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, head)


def _verify_anchor(
    path: Path,
    pinned_key: Ed25519PublicKey | None,
) -> tuple[list[Finding], dict[str, Any] | None]:
    """Return (findings, trusted anchor body or None)."""

    head = _head_path(path)
    if not head.exists():
        return [], None

    findings: list[Finding] = []
    try:
        raw = head.read_bytes()
        parsed = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        findings.append(
            _finding(
                "audit:anchor",
                "audit_anchor_unreadable",
                f"the signed head anchor is unreadable: {exc}",
                evidence={"path": str(head), "error": str(exc)},
            )
        )
        return findings, None

    if not isinstance(parsed, dict) or not isinstance(parsed.get("signature"), str):
        findings.append(
            _finding(
                "audit:anchor",
                "audit_anchor_malformed",
                "the head anchor has no string signature field",
                evidence={"path": str(head)},
            )
        )
        return findings, None

    signature = parsed["signature"]
    body = {key: value for key, value in parsed.items() if key != "signature"}
    required = ("entries", "last_entry_hash", "public_key")
    missing = [key for key in required if key not in body]
    if missing or not isinstance(body.get("entries"), int) or body["entries"] < 0:
        findings.append(
            _finding(
                "audit:anchor",
                "audit_anchor_malformed",
                f"the head anchor is missing/invalid fields: {missing or ['entries']}",
                evidence={"path": str(head)},
            )
        )
        return findings, None

    try:
        anchor_key = load_public_key(body["public_key"])
    except (ValueError, TypeError, OSError) as exc:
        findings.append(
            _finding(
                "audit:anchor",
                "audit_anchor_public_key_unparseable",
                f"the head anchor public key is unreadable: {exc}",
                evidence={"error": str(exc)},
            )
        )
        return findings, None

    if pinned_key is not None and not _same_key(anchor_key, pinned_key):
        findings.append(
            _finding(
                "audit:anchor",
                "audit_anchor_public_key_mismatch",
                "the head anchor was signed by a different key than the pinned audit key",
            )
        )
        return findings, None

    try:
        anchor_key.verify(_unb64(signature), canonical_json(body))
    except (InvalidSignature, binascii.Error, ValueError, TypeError) as exc:
        findings.append(
            _finding(
                "audit:anchor",
                "audit_anchor_signature_invalid",
                f"the head anchor signature is invalid ({type(exc).__name__})",
                evidence={"error": str(exc)},
            )
        )
        return findings, None

    return findings, {
        "entries": body["entries"],
        "last_entry_hash": body.get("last_entry_hash"),
        "last_entry_id": body.get("last_entry_id"),
        "public_key": body["public_key"],
    }


# ---------------------------------------------------------------------------
# audit log verification
# ---------------------------------------------------------------------------
def _verify_audit_file(
    path: str | Path,
    pinned_key: Ed25519PublicKey | None = None,
    expected_count: int | None = None,
    expected_last_hash: str | None = None,
) -> list[Finding]:
    p = Path(path)
    findings: list[Finding] = []

    if not p.exists():
        return [
            _finding(
                "audit:log",
                "audit_log_missing",
                f"audit log does not exist: {p}",
                evidence={"path": str(p)},
            )
        ]

    lines, error = _read_lines(p)
    if lines is None:
        return [
            _finding(
                "audit:log",
                "audit_log_unreadable",
                error or "audit log could not be read",
                evidence={"path": str(p)},
            )
        ]

    prev_hash = GENESIS_HASH
    expected_id = 0
    last_hash: str | None = None
    last_id: int | None = None
    chain_key = pinned_key
    entry_count = 0

    for index, line in enumerate(lines):
        line_no = index + 1
        if line.strip() == "":
            findings.append(
                _finding(
                    f"audit:line-{line_no}",
                    "audit_blank_line",
                    f"line {line_no} is blank; an append-only log must not contain blank lines",
                    evidence={"line": line_no},
                )
            )
            continue

        entry_count += 1
        try:
            entry = AuditEntry.model_validate_json(line)
        except Exception as exc:  # noqa: BLE001 - tampered input must not crash the verifier
            findings.append(
                _finding(
                    f"audit:line-{line_no}",
                    "audit_line_unparseable",
                    f"line {line_no} is not a valid AuditEntry: {exc}",
                    evidence={
                        "line": line_no,
                        "entry_id": expected_id,
                        "error": str(exc),
                    },
                )
            )
            expected_id += 1
            continue

        asset = f"audit:{entry.entry_id}"

        # 1. entry id continuity (deletions, insertions, reordering).
        if entry.entry_id != expected_id:
            findings.append(
                _finding(
                    asset,
                    "audit_entry_id_discontinuity",
                    f"line {line_no} has entry_id {entry.entry_id}, expected {expected_id}",
                    evidence={
                        "line": line_no,
                        "entry_id": entry.entry_id,
                        "expected_entry_id": expected_id,
                    },
                )
            )

        # 2. hash chain to the previous entry.
        if entry.prev_entry_hash != prev_hash:
            findings.append(
                _finding(
                    asset,
                    "audit_chain_break",
                    f"entry {entry.entry_id} points at the wrong predecessor",
                    evidence={
                        "line": line_no,
                        "entry_id": entry.entry_id,
                        "expected_prev_entry_hash": prev_hash,
                        "actual_prev_entry_hash": entry.prev_entry_hash,
                    },
                )
            )

        # 3. self-hash over the body.
        try:
            computed = entry.compute_hash()
        except (TypeError, ValueError) as exc:
            computed = None
            findings.append(
                _finding(
                    asset,
                    "audit_entry_hash_uncomputable",
                    f"entry {entry.entry_id} cannot be hashed: {exc}",
                    evidence={"line": line_no, "entry_id": entry.entry_id, "error": str(exc)},
                )
            )
        if computed is not None and computed != entry.entry_hash:
            findings.append(
                _finding(
                    asset,
                    "audit_entry_hash_mismatch",
                    f"entry {entry.entry_id} content does not match its entry_hash",
                    evidence={
                        "line": line_no,
                        "entry_id": entry.entry_id,
                        "expected_entry_hash": entry.entry_hash,
                        "actual_entry_hash": computed,
                    },
                )
            )

        # 4. exact canonical serialization (catches whitespace/key-order-only edits).
        try:
            canonical_line = canonical_json(entry).decode("utf-8")
        except (TypeError, ValueError):
            canonical_line = None
        if canonical_line is not None and canonical_line != line:
            findings.append(
                _finding(
                    asset,
                    "audit_noncanonical_serialization",
                    f"line {line_no} is not the canonical serialization of entry "
                    f"{entry.entry_id}",
                    evidence={"line": line_no, "entry_id": entry.entry_id},
                )
            )

        # 5. signature and signer-key consistency.
        record_key: Ed25519PublicKey | None = None
        if entry.public_key:
            try:
                record_key = load_public_key(entry.public_key)
            except (ValueError, TypeError, OSError) as exc:
                findings.append(
                    _finding(
                        asset,
                        "audit_public_key_unparseable",
                        f"entry {entry.entry_id} carries an unreadable public key: {exc}",
                        evidence={"line": line_no, "entry_id": entry.entry_id, "error": str(exc)},
                    )
                )

        if chain_key is None and record_key is not None:
            chain_key = record_key

        if (
            chain_key is not None
            and record_key is not None
            and not _same_key(chain_key, record_key)
        ):
            findings.append(
                _finding(
                    asset,
                    "audit_public_key_mismatch",
                    f"entry {entry.entry_id} was signed by a different key than the "
                    f"chain key",
                    evidence={
                        "line": line_no,
                        "entry_id": entry.entry_id,
                        "public_key": entry.public_key,
                    },
                )
            )

        verify_key = chain_key or record_key
        if not entry.signature_ed25519:
            findings.append(
                _finding(
                    asset,
                    "audit_signature_missing",
                    f"entry {entry.entry_id} has no Ed25519 signature",
                    evidence={"line": line_no, "entry_id": entry.entry_id},
                )
            )
        elif verify_key is None:
            findings.append(
                _finding(
                    asset,
                    "audit_public_key_missing",
                    f"entry {entry.entry_id} has no public key and the verifier was not "
                    f"given one",
                    evidence={"line": line_no, "entry_id": entry.entry_id},
                )
            )
        else:
            try:
                verify_key.verify(
                    _unb64(entry.signature_ed25519), entry.signable_bytes()
                )
            except (InvalidSignature, binascii.Error, ValueError, TypeError) as exc:
                findings.append(
                    _finding(
                        asset,
                        "audit_signature_invalid",
                        f"entry {entry.entry_id} signature is invalid "
                        f"({type(exc).__name__})",
                        evidence={
                            "line": line_no,
                            "entry_id": entry.entry_id,
                            "error": str(exc),
                        },
                    )
                )

        prev_hash = entry.entry_hash
        last_hash = entry.entry_hash
        last_id = entry.entry_id
        expected_id = entry.entry_id + 1

    # 6. signed head anchor: length + last hash.
    anchor_findings, anchor = _verify_anchor(p, pinned_key)
    findings.extend(anchor_findings)

    expectations: list[tuple[str, int, str | None]] = []
    if expected_count is not None:
        expectations.append(("the live audit logger", int(expected_count), expected_last_hash))
    if anchor is not None:
        expectations.append(
            ("the signed head anchor", int(anchor["entries"]), anchor.get("last_entry_hash"))
        )

    for source, count, last in expectations:
        if entry_count < count:
            findings.append(
                _finding(
                    "audit:log",
                    "audit_log_truncated",
                    f"audit log has {entry_count} entries but {source} records {count}; "
                    f"{count - entry_count} line(s) were removed from the tail",
                    evidence={
                        "entry_id": entry_count,
                        "expected_entries": count,
                        "actual_entries": entry_count,
                        "anchor_source": source,
                    },
                )
            )
        elif entry_count == count and last and last_hash != last:
            findings.append(
                _finding(
                    "audit:log",
                    "audit_tail_hash_mismatch",
                    f"audit log ends with a different hash than {source}",
                    evidence={
                        "entry_id": entry_count - 1 if entry_count else None,
                        "expected_last_entry_hash": last,
                        "actual_last_entry_hash": last_hash,
                        "anchor_source": source,
                    },
                )
            )

    return findings


# ---------------------------------------------------------------------------
# audit logger
# ---------------------------------------------------------------------------
class AuditLogger:
    """Append-only, signed, hash-chained audit trail.

    ``private_key`` may be an ``Ed25519PrivateKey`` or a path/PEM.  When omitted on a new
    log an ephemeral key is generated so that entries are still signed; production callers
    should always supply a persisted offline key and pass the matching ``public_key_b64``
    as a pin.
    """

    def __init__(
        self,
        path: str | Path,
        private_key: Ed25519PrivateKey | str | bytes | Path | None = None,
        public_key_b64: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.entries: list[AuditEntry] = []
        self._next_id = 0
        self._prev_hash = GENESIS_HASH
        self._expected_count = 0
        self._expected_last_hash: str | None = None

        if self.path.exists():
            lines, _error = _read_lines(self.path)
            if lines is not None:
                non_empty = [line for line in lines if line.strip() != ""]
                self._expected_count = len(non_empty)
                for line in non_empty:
                    try:
                        entry = AuditEntry.model_validate_json(line)
                    except Exception:  # noqa: BLE001 - tolerate a pre-existing corrupt log
                        continue
                    self.entries.append(entry)
                    self._next_id = max(self._next_id, entry.entry_id + 1)
                    self._prev_hash = entry.entry_hash
                if non_empty:
                    try:
                        tail = AuditEntry.model_validate_json(non_empty[-1])
                    except Exception:  # noqa: BLE001
                        self._expected_last_hash = None
                    else:
                        self._expected_last_hash = tail.entry_hash

        self._private_key: Ed25519PrivateKey | None
        if private_key is None:
            self._private_key = None
        else:
            self._private_key = (
                private_key
                if isinstance(private_key, Ed25519PrivateKey)
                else load_private_key(private_key)
            )

        pin = public_key_b64
        if self._private_key is not None:
            self._public_b64 = _public_key_b64(self._private_key.public_key())
            if pin is not None:
                pin_key = load_public_key(pin)
                if not _same_key(pin_key, self._private_key.public_key()):
                    raise ValueError(
                        "public_key_b64 does not match the supplied private key"
                    )
        else:
            # New log + no key: generate an ephemeral signer so entries are never unsigned.
            if not self.entries and pin is None:
                self._private_key = Ed25519PrivateKey.generate()
                self._public_b64 = _public_key_b64(self._private_key.public_key())
            else:
                self._public_b64 = pin or (
                    self.entries[-1].public_key if self.entries else ""
                )
                if pin is not None:
                    # Fail fast if the pin is unparseable.
                    load_public_key(pin)

    @property
    def last_entry_hash(self) -> str:
        return self._prev_hash

    def append(self, action: str, payload: dict[str, Any]) -> AuditEntry:
        """Append one signed entry, fsync the log and update the signed head anchor."""

        if self._private_key is None:
            raise ValueError(
                "a private signing key is required to append to an existing signed log"
            )
        if not isinstance(action, str) or not action:
            raise ValueError("action must be a non-empty string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        entry = AuditEntry(
            entry_id=self._next_id,
            timestamp=utcnow(),
            action=action,
            payload=payload,
            prev_entry_hash=self._prev_hash,
        )
        entry.entry_hash = entry.compute_hash()
        entry.signature_ed25519 = _b64(
            self._private_key.sign(entry.signable_bytes())
        )
        entry.public_key = self._public_b64

        line = canonical_json(entry).decode("utf-8")
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        self.entries.append(entry)
        self._next_id = entry.entry_id + 1
        self._prev_hash = entry.entry_hash
        self._expected_count += 1
        self._expected_last_hash = entry.entry_hash

        _write_anchor(
            self.path,
            self._expected_count,
            self._prev_hash,
            entry.entry_id,
            self._private_key,
        )
        return entry

    @property
    def public_key_b64(self) -> str:
        return self._public_b64

    def verify(self) -> list[Finding]:
        """Verify the on-disk log against the chain, signatures and live tail anchor."""

        pinned = load_public_key(self._public_b64) if self._public_b64 else None
        return _verify_audit_file(
            self.path,
            pinned_key=pinned,
            expected_count=self._expected_count,
            expected_last_hash=self._expected_last_hash,
        )


def verify_audit_log(
    path: str | Path,
    public_key: (
        Ed25519PublicKey
        | Ed25519PrivateKey
        | str
        | bytes
        | Path
        | None
    ) = None,
) -> list[Finding]:
    """Standalone verification of an audit log file.

    Pass the pinned public key whenever possible.  Without it the first entry's key is
    trusted, and a fully re-signed forgery is out of scope.  Tail truncation is detected
    via the signed ``<log>.head`` anchor when that anchor file is available.
    """

    pinned: Ed25519PublicKey | None = None
    if public_key is not None and not (isinstance(public_key, str) and public_key == ""):
        try:
            pinned = load_public_key(public_key)
        except (ValueError, TypeError, OSError) as exc:
            return [
                _finding(
                    "audit:log",
                    "audit_public_key_unparseable",
                    f"the verification public key could not be loaded: {exc}",
                    evidence={"error": str(exc)},
                )
            ]
    return _verify_audit_file(path, pinned_key=pinned)


# ---------------------------------------------------------------------------
# assurance report
# ---------------------------------------------------------------------------
def _coerce_access_mode(value: AccessLevel | str | None) -> AccessLevel:
    if isinstance(value, AccessLevel):
        return value
    if value is None:
        return AccessLevel.WHITE_BOX
    try:
        return AccessLevel(value)
    except ValueError as exc:
        raise ValueError(f"invalid access_mode: {value!r}") from exc


def _merge_findings(findings: Iterable[Finding]) -> list[Finding]:
    merged: list[Finding] = []
    seen: set[tuple[Any, ...]] = set()
    for finding in findings:
        key = (
            finding.asset_id,
            finding.category,
            finding.severity.value,
            finding.reason,
        )
        if key not in seen:
            seen.add(key)
            merged.append(finding)
    return merged


def _disposition(findings: Sequence[Finding]) -> Disposition:
    severities = {finding.severity for finding in findings}
    if Severity.HIGH in severities or Severity.CRITICAL in severities:
        return Disposition.QUARANTINE
    if Severity.MEDIUM in severities:
        return Disposition.REVIEW
    return Disposition.ACCEPT


def _first_bad_entry(findings: Sequence[Finding]) -> int | None:
    candidates: list[int] = []
    for finding in findings:
        evidence = finding.evidence if isinstance(finding.evidence, dict) else {}
        for key in ("entry_id", "line"):
            value = evidence.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                candidates.append(value)
                break
    return min(candidates) if candidates else None


def _audit_snapshot(
    path: Path,
    pinned: Ed25519PublicKey | None = None,
) -> tuple[list[Finding], int, bool]:
    findings = _verify_audit_file(path, pinned_key=pinned)
    lines, _error = _read_lines(path) if path.exists() else (None, None)
    count = 0 if lines is None else sum(1 for line in lines if line.strip() != "")
    return findings, count, _head_path(path).exists()


class AssuranceReportBuilder:
    """Aggregate module findings into one signed, coverage-annotated report."""

    def __init__(
        self,
        *,
        subject: dict[str, Any],
        access_mode: AccessLevel | str,
        audit_path: str | Path | None = None,
        policy: Any | None = None,
    ) -> None:
        if not isinstance(subject, dict):
            raise TypeError("subject must be a dict")
        self.subject = dict(subject)
        self.access_mode = _coerce_access_mode(access_mode)
        self.audit_path = None if audit_path is None else Path(audit_path)
        # A ``PolicyConfig`` (duck-typed to avoid an import cycle at module load).
        self.policy = policy

        self._findings: list[Finding] = []
        self._module_summaries: list[ModuleSummary] = []
        self._source_risks: list[SourceRiskAssessment] = []

    # -- inputs ---------------------------------------------------------------
    def add_findings(self, findings: Iterable[Finding | dict[str, Any]]) -> None:
        if findings is None:
            return
        if isinstance(findings, (Finding, dict)):
            findings = [findings]
        for finding in findings:
            if isinstance(finding, Finding):
                self._findings.append(finding)
            else:
                self._findings.append(Finding.model_validate(finding))

    def add_module_summary(
        self, summary: ModuleSummary | dict[str, Any] | Iterable[ModuleSummary | dict[str, Any]]
    ) -> None:
        if summary is None:
            return
        if isinstance(summary, (ModuleSummary, dict)):
            summary = [summary]
        for item in summary:
            if isinstance(item, ModuleSummary):
                self._module_summaries.append(item)
            else:
                self._module_summaries.append(ModuleSummary.model_validate(item))

    def add_source_risks(
        self,
        risks: SourceRiskAssessment | dict[str, Any] | Iterable[SourceRiskAssessment | dict[str, Any]],
    ) -> None:
        if risks is None:
            return
        if isinstance(risks, (SourceRiskAssessment, dict)):
            risks = [risks]
        for risk in risks:
            if isinstance(risk, SourceRiskAssessment):
                self._source_risks.append(risk)
            else:
                self._source_risks.append(SourceRiskAssessment.model_validate(risk))

    # -- coverage -------------------------------------------------------------
    def coverage(self) -> CoverageStatement:
        return CoverageStatement(
            generated_at=utcnow(),
            access_mode=self.access_mode,
            supported_attacks=[
                "post-hoc payload edits in a signed inference record (Ed25519 signature over canonical JSON)",
                "deletion, insertion, reordering or replay of records inside a signed inference chain (sequence_id, prev_record_hash, duplicate nonce)",
                "substitution of the model artifact through a mismatch between the expected and signed model_sha256",
                "editing, deleting, reordering or truncating audit-log lines (hash chain, signatures and signed head anchor)",
                "training-data label flipping, duplicate contamination and distribution shift when the relevant module executed",
                "white-box backdoor/trigger signatures, or black-box fingerprint and STRIP heuristics, with the confidence reported in each finding",
                "Spectral Signatures (SVD embedding outlier detection) for stealthy poisoned sub-populations when a white-box model is available",
            ],
            unsupported_attacks=[
                "adversarial examples or at-inference evasion that the model itself falls for",
                "a compromised signing key: anyone holding the private key can produce valid signatures",
                "simultaneous rollback of an audit log and its head anchor to an older internally consistent state",
                "deletion of the newest record when no external head anchor or independent witness is retained",
                "OS/kernel/process tampering, memory scraping, side channels or physical camera tampering",
                "poisoning introduced before provenance metadata was captured, or malicious labels inside an otherwise intact dataset",
                "proof that a model with the expected hash is benign, or that black-box checks found every backdoor",
            ],
            assumptions=[
                "Ed25519 private keys are stored offline and the verifier obtains the authentic public key out of band",
                "the signed inference chain is verified with a pinned public key, not only with the key embedded in the records",
                "the audit log and its .head anchor are on media the adversary cannot silently rewrite, or are exported to an independent witness",
                "SHA-256 and Ed25519 remain cryptographically sound",
                "statistical detectors were calibrated on data representative of the deployment domain",
                "timestamps are self-asserted by the signing host; there is no trusted external clock",
            ],
            limitations=[
                "Signatures prove integrity and key possession, not honest human approval or correct model behaviour.",
                "Signatures provide no confidentiality; payloads remain readable on disk.",
                "Tail truncation of an inference chain is undetectable without an external head anchor.",
                "Audit tail truncation is detectable only while the signed .head anchor is newer than the log and is not rolled back.",
                "A single SHA-256 match does not prove the weights are benign or that the model was not trained on poisoned data.",
                "Black-box trigger detection is heuristic; absence of a finding is not proof of absence of a backdoor.",
                "Detectors can produce false positives and false negatives; each finding carries a confidence value.",
                "Policy waivers are only as trustworthy as the approval process that issued them; expired waivers are reported as MEDIUM findings, not silently honoured.",
                "100% offline operation means no revocation service, transparency log or remote attestation is consulted.",
            ],
        )

    # -- build ----------------------------------------------------------------
    def build(self, run_id: str | None = None) -> AssuranceReport:
        audit_findings: list[Finding] = []
        audit_ref: AuditRef | None = None

        findings = list(self._findings)
        if self.audit_path is not None:
            audit_findings, entry_count, anchored = _audit_snapshot(self.audit_path)
            findings = _merge_findings(findings + audit_findings)

            notes: list[str] = []
            if not self.audit_path.exists():
                notes.append("audit log was configured but does not exist")
            elif not anchored:
                notes.append(
                    "no signed .head anchor found: audit tail truncation cannot be "
                    "independently verified"
                )
            else:
                notes.append("signed .head anchor present")
            for finding in audit_findings[:8]:
                notes.append(f"{finding.category}: {finding.reason}")
            if len(audit_findings) > 8:
                notes.append(f"... {len(audit_findings) - 8} further audit finding(s)")

            audit_ref = AuditRef(
                log_path=str(self.audit_path),
                entries=entry_count,
                chain_verified=not audit_findings,
                first_bad_entry=_first_bad_entry(audit_findings),
                notes=notes,
            )
        else:
            findings = _merge_findings(findings)

        created_at = utcnow()
        if not run_id:
            basis = {
                "subject": self.subject,
                "access_mode": self.access_mode.value,
                "findings": [finding.model_dump(mode="json") for finding in findings],
                "module_summaries": [
                    summary.model_dump(mode="json") for summary in self._module_summaries
                ],
                "source_risks": [
                    risk.model_dump(mode="json") for risk in self._source_risks
                ],
            }
            run_id = "run-" + digest_bytes(canonical_json(basis))[:16]

        report = AssuranceReport(
            run_id=str(run_id),
            created_at=created_at,
            subject=dict(self.subject),
            access_mode=self.access_mode,
            findings=findings,
            module_summaries=list(self._module_summaries),
            source_risks=list(self._source_risks),
            overall_disposition=_disposition(findings),
            coverage=self.coverage(),
            audit=audit_ref,
            signature=None,
        )
        report.recount()
        if self.policy is not None:
            from .policy import evaluate_policy

            evaluation = evaluate_policy(report, self.policy)
            # Expired waivers become MEDIUM findings and are part of the signed body.
            report.findings.extend(evaluation.policy_findings)
            report.recount()
            report.overall_disposition = evaluation.final_disposition
            report.subject["policy_evaluation"] = evaluation.to_dict()
        return report

    # -- signing --------------------------------------------------------------
    def sign(
        self,
        report: AssuranceReport,
        private_key: Ed25519PrivateKey | str | bytes | Path,
    ) -> AssuranceReport:
        """Sign the canonical report body (everything except ``signature``)."""

        key = (
            private_key
            if isinstance(private_key, Ed25519PrivateKey)
            else load_private_key(private_key)
        )
        report.signature = None
        message = canonical_json(report.model_dump(mode="json", exclude={"signature"}))
        report.signature = ReportSignature(
            public_key=_public_key_b64(key.public_key()),
            signature=_b64(key.sign(message)),
        )
        return report


def verify_report_signature(
    report: AssuranceReport,
    public_key: Ed25519PublicKey | Ed25519PrivateKey | str | bytes | Path | None = None,
) -> bool:
    """Convenience verifier matching :meth:`AssuranceReportBuilder.sign`."""

    if report.signature is None:
        return False
    try:
        key = load_public_key(public_key or report.signature.public_key)
        message = canonical_json(
            report.model_dump(mode="json", exclude={"signature"})
        )
        key.verify(_unb64(report.signature.signature), message)
    except (InvalidSignature, ValueError, TypeError, OSError, binascii.Error):
        return False
    return True
