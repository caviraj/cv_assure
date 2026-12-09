"""Signing, chaining, tamper detection and report governance."""

from __future__ import annotations

import json

import pytest

from cv_assure.core.schemas import (
    Disposition,
    Finding,
    ModuleSummary,
    Severity,
    canonical_json,
    utcnow,
)
from cv_assure.modules.governance import (
    AssuranceReportBuilder,
    AuditLogger,
    verify_audit_log,
    verify_report_signature,
)
from cv_assure.modules.provenance import (
    generate_keypair,
    load_private_key,
    public_key_b64,
    sign_inference_record,
    verify_inference_chain,
)


@pytest.fixture()
def keypair(tmp_path):
    private_path = tmp_path / "keys" / "ed25519.pem"
    pem, public = generate_keypair(private_path)
    assert pem and len(public) > 20
    return private_path, load_private_key(private_path), public


def _chain(private_key, count: int = 3) -> list:
    from cv_assure.core.schemas import GENESIS_HASH

    records = []
    previous = GENESIS_HASH
    for sequence in range(count):
        record = sign_inference_record(
            image_bytes=f"image-{sequence}".encode(),
            model_sha256="a" * 64,
            config_dict={"threshold": 0.5, "sequence": sequence},
            output_payload={"class": sequence % 3, "confidence": 0.9},
            sequence_id=sequence,
            prev_record_hash=previous,
            private_key=private_key,
        )
        records.append(record)
        previous = record.record_hash()
    return records


def test_clean_chain_verifies(keypair):
    _path, private_key, public = keypair
    records = _chain(private_key)
    assert verify_inference_chain(records, public) == []


def test_envelope_matches_prd_7_2(keypair):
    _path, private_key, _public = keypair
    record = _chain(private_key, 1)[0]
    prd = record.to_prd_dict()
    for key in (
        "sequence_id",
        "utc_timestamp",
        "nonce",
        "input_sha256",
        "model_sha256",
        "config_sha256",
        "output_payload",
        "prev_record_hash",
        "signature_ed25519",
    ):
        assert key in prd, key

    from cv_assure.core.schemas import InferenceEnvelope

    loaded = InferenceEnvelope.model_validate(prd)
    assert loaded.signature == record.signature
    assert loaded.payload == record.payload
    assert loaded.image_sha256 == record.image_sha256
    assert loaded.timestamp == record.timestamp


def test_payload_edit_is_rejected(keypair):
    _path, private_key, public = keypair
    records = _chain(private_key)
    records[1].payload["confidence"] = 0.01
    findings = verify_inference_chain(records, public)
    assert findings
    assert all(f.severity is Severity.CRITICAL for f in findings)
    assert all(f.recommended_disposition is Disposition.QUARANTINE for f in findings)


def test_deleted_record_breaks_chain(keypair):
    _path, private_key, public = keypair
    records = _chain(private_key)
    del records[1]
    findings = verify_inference_chain(records, public)
    assert any("chain" in f.category or "sequence" in f.category for f in findings)


def test_replayed_record_is_rejected(keypair):
    _path, private_key, public = keypair
    records = _chain(private_key)
    findings = verify_inference_chain(records + [records[0]], public)
    assert any("nonce" in f.category or "sequence" in f.category for f in findings)


def test_audit_log_roundtrip(keypair, tmp_path):
    _path, private_key, public = keypair
    logger = AuditLogger(tmp_path / "audit.jsonl", private_key=private_key, public_key_b64=public)
    for i in range(4):
        logger.append("scan", {"run": i})
    assert verify_audit_log(tmp_path / "audit.jsonl", public) == []
    assert len(logger.entries) == 4


def test_audit_log_detects_edit(keypair, tmp_path):
    _path, private_key, public = keypair
    logger = AuditLogger(tmp_path / "audit.jsonl", private_key=private_key, public_key_b64=public)
    for i in range(3):
        logger.append("scan", {"run": i})
    path = tmp_path / "audit.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[1])
    entry["payload"]["run"] = 99
    lines[1] = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert verify_audit_log(path, public)


def test_audit_log_detects_deletion(keypair, tmp_path):
    _path, private_key, public = keypair
    logger = AuditLogger(tmp_path / "audit.jsonl", private_key=private_key, public_key_b64=public)
    for i in range(4):
        logger.append("scan", {"run": i})
    path = tmp_path / "audit.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:2] + lines[3:]) + "\n", encoding="utf-8")
    assert verify_audit_log(path, public)


def test_audit_log_detects_tail_truncation(keypair, tmp_path):
    _path, private_key, public = keypair
    logger = AuditLogger(tmp_path / "audit.jsonl", private_key=private_key, public_key_b64=public)
    for i in range(4):
        logger.append("scan", {"run": i})
    path = tmp_path / "audit.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    findings = verify_audit_log(path, public)
    assert findings


def _report_builder(tmp_path, findings):
    builder = AssuranceReportBuilder(
        subject={"dataset": {"samples": 3, "format": "coco"}},
        access_mode="white_box",
        audit_path=None,
    )
    builder.add_findings(findings)
    builder.add_module_summary(
        ModuleSummary(module="data_integrity", status="ok", confidence=0.8)
    )
    return builder


def _finding(severity: Severity) -> Finding:
    return Finding(
        asset_id="sample",
        category="test.category",
        severity=severity,
        confidence=0.9,
        reason="test",
        module="data_integrity",
    )


@pytest.mark.parametrize(
    "severity,expected",
    [
        (Severity.LOW, Disposition.ACCEPT),
        (Severity.MEDIUM, Disposition.REVIEW),
        (Severity.HIGH, Disposition.QUARANTINE),
        (Severity.CRITICAL, Disposition.QUARANTINE),
    ],
)
def test_report_disposition(keypair, tmp_path, severity, expected):
    _path, private_key, _public = keypair
    builder = _report_builder(tmp_path, [_finding(severity)])
    report = builder.build()
    assert report.overall_disposition is expected
    assert report.coverage is not None
    assert report.coverage.supported_attacks
    assert report.coverage.unsupported_attacks
    assert report.severity_counts[severity.value] == 1


def test_report_signature(keypair, tmp_path):
    _path, private_key, public = keypair
    builder = _report_builder(tmp_path, [_finding(Severity.LOW)])
    report = builder.sign(builder.build(), private_key)
    assert report.signature is not None
    assert verify_report_signature(report, public) is True

    # Any change to the signed body must invalidate the signature.
    report.subject["tampered"] = True
    report.overall_disposition = Disposition.ACCEPT
    report.recount()
    assert verify_report_signature(report, public) is False
    # sanity: canonical serialisation is stable
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert utcnow().endswith("+00:00") or utcnow().endswith("Z")
