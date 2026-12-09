"""v2.0 production features: policy, remediation, spectral signatures, diff, exports, API."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from typer.testing import CliRunner

from cv_assure.cli import app
from cv_assure.core.datasets import load_dataset
from cv_assure.core.schemas import (
    AssuranceReport,
    Disposition,
    Finding,
    ModuleSummary,
    Severity,
    canonical_json,
    utcnow,
)
from cv_assure.modules.diff import diff_exit_code, diff_reports
from cv_assure.modules.exporters import render_html_report, render_sarif_report
from cv_assure.modules.policy import PolicyConfig, PolicyWaiver, evaluate_policy
from cv_assure.modules.provenance import (
    generate_keypair,
    load_private_key,
    load_public_key,
)
from cv_assure.modules.remediation import export_clean_dataset
from redteam.generate_synthetic_dataset import build

runner = CliRunner()


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2_fixture")
    return build(root / "data", seed=0, images=9)


def _report(
    findings: list[Finding],
    *,
    disposition: Disposition = Disposition.ACCEPT,
    modules: list[ModuleSummary] | None = None,
    sources: list | None = None,
    subject: dict | None = None,
) -> AssuranceReport:
    report = AssuranceReport(
        run_id="run-v2",
        created_at=utcnow(),
        findings=list(findings),
        module_summaries=list(modules or []),
        source_risks=list(sources or []),
        overall_disposition=disposition,
        subject=dict(subject or {"dataset": {"samples": 1, "format": "coco"}}),
    )
    report.recount()
    return report


def _finding(
    asset_id: str,
    category: str,
    severity: Severity,
    disposition: Disposition,
    module: str = "data_integrity",
    reason: str = "test finding",
    confidence: float = 0.9,
) -> Finding:
    return Finding(
        asset_id=asset_id,
        category=category,
        severity=severity,
        confidence=confidence,
        reason=reason,
        recommended_disposition=disposition,
        module=module,
    )


# ---------------------------------------------------------------------------
# 1. policy engine
# ---------------------------------------------------------------------------
def test_policy_engine_blocks_and_waivers():
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()

    blocked = _finding(
        "a1", "model.substitution", Severity.HIGH, Disposition.QUARANTINE,
        module="model_integrity",
    )
    waived = _finding(
        "a2", "label_flip_suspicion", Severity.HIGH, Disposition.QUARANTINE,
        reason="waived by security",
    )
    expired_target = _finding(
        "a3", "near_duplicate_cluster", Severity.MEDIUM, Disposition.REVIEW,
        confidence=0.7,
    )
    report = _report([blocked, waived, expired_target])

    policy = PolicyConfig(
        policy_id="test",
        version="1.0",
        blocked_categories=["model.substitution"],
        waivers=[
            PolicyWaiver(
                asset_id="a2",
                category="label_flip_suspicion",
                reason="accepted",
                approved_by="security-lead",
                expires_at_utc=future,
            ),
            PolicyWaiver(
                asset_id="a3",
                category="near_duplicate_cluster",
                reason="stale",
                approved_by="security-lead",
                expires_at_utc=past,
            ),
        ],
    )
    result = evaluate_policy(report, policy)

    assert result.final_disposition is Disposition.QUARANTINE
    assert "a2:label_flip_suspicion" in result.applied_waivers
    assert "a3:near_duplicate_cluster" in result.expired_waivers
    assert any(
        finding.category == "policy.waiver_expired" and finding.asset_id == "a3"
        for finding in result.policy_findings
    )
    assert any("blocked_categories" in violation for violation in result.violations)
    # The active waiver removed the second HIGH finding: only the blocked one remains.
    assert result.severity_counts["HIGH"] == 1
    assert any("high_findings: 1 >" in violation for violation in result.violations)
    assert len(result.policy_sha256) == 64

    # Suppression alone (no blocked category) yields ACCEPT.
    suppressed = evaluate_policy(
        _report([waived]),
        PolicyConfig(
            policy_id="waive-only",
            version="1.0",
            waivers=[policy.waivers[0]],
        ),
    )
    assert suppressed.final_disposition is Disposition.ACCEPT
    assert suppressed.violations == []


# ---------------------------------------------------------------------------
# 2. atomic remediation
# ---------------------------------------------------------------------------
def test_remediate_coco_and_yolo_clean_export(fixture, tmp_path):
    key_path = tmp_path / "keys" / "ed.pem"
    generate_keypair(key_path)
    private_key = load_private_key(key_path)

    coco = load_dataset(fixture.annotation, "coco")
    victim = coco.samples[0]
    report = _report(
        [
            _finding(
                victim.sample_id,
                "trigger_spatial_hf",
                Severity.HIGH,
                Disposition.QUARANTINE,
                reason="poisoned",
            ),
            _finding(
                coco.samples[1].sample_id,
                "near_duplicate_cluster",
                Severity.LOW,
                Disposition.REVIEW,
                reason="review only, keep",
            ),
        ]
    )

    coco_out = tmp_path / "clean_coco"
    manifest = export_clean_dataset(coco, report, coco_out, private_key=private_key)
    assert manifest["original_count"] == len(coco.samples)
    assert manifest["clean_count"] == len(coco.samples) - 1
    assert manifest["removed_asset_ids"] == [victim.sample_id]
    assert len(manifest["clean_dataset_sha256"]) == 64
    assert manifest["signature_ed25519"] and manifest["public_key"]
    assert (coco_out / "remediation_manifest.json").is_file()
    assert (coco_out / "metadata.csv").is_file()

    body = {
        key: value
        for key, value in manifest.items()
        if key not in ("signature_ed25519", "public_key")
    }
    load_public_key(manifest["public_key"]).verify(
        base64.b64decode(manifest["signature_ed25519"]), canonical_json(body)
    )

    clean = load_dataset(coco_out / "ann.json", "coco")
    assert len(clean.samples) == len(coco.samples) - 1
    assert victim.sample_id not in {sample.sample_id for sample in clean.samples}

    bundle = json.loads((coco_out / "ann.json").read_text(encoding="utf-8"))
    image_ids = {image["id"] for image in bundle["images"]}
    category_ids = {category["id"] for category in bundle["categories"]}
    assert len(image_ids) == len(clean.samples)
    for annotation in bundle["annotations"]:
        assert annotation["image_id"] in image_ids
        assert annotation["category_id"] in category_ids
        assert annotation["bbox"][2] > 0 and annotation["bbox"][3] > 0

    yolo = load_dataset(fixture.yolo_yaml, "yolo")
    yolo_out = tmp_path / "clean_yolo"
    yolo_manifest = export_clean_dataset(yolo, report, yolo_out, private_key=private_key)
    assert yolo_manifest["clean_count"] == len(yolo.samples) - 1
    clean_yolo = load_dataset(yolo_out / "data.yaml", "yolo")
    assert len(clean_yolo.samples) == len(yolo.samples) - 1
    assert victim.sample_id not in {sample.sample_id for sample in clean_yolo.samples}


# ---------------------------------------------------------------------------
# 3. spectral signatures
# ---------------------------------------------------------------------------
def test_spectral_signatures_whitebox_and_blackbox(fixture):
    from cv_assure.core.models import ModelWrapper
    from cv_assure.modules.data_integrity import (
        _detect_spectral_signatures,
        scan_training_data,
    )

    rng = np.random.default_rng(0)
    dim = 8
    embeddings: list[np.ndarray] = []
    labels: list[int] = []
    ids: list[str] = []
    for class_id in range(3):
        centre = rng.normal(size=dim)
        for index in range(12):
            embeddings.append(centre + rng.normal(scale=0.08, size=dim))
            labels.append(class_id)
            ids.append(f"c{class_id}_{index}")

    # A single poisoned embedding far along one direction dominates the class SVD.
    embeddings[0] = embeddings[0] + 60.0 * np.eye(dim)[0]
    findings = _detect_spectral_signatures(np.stack(embeddings), labels, ids)

    flagged = next(
        (finding for finding in findings if finding.asset_id == "c0_0"), None
    )
    assert flagged is not None
    assert flagged.category == "trigger_spectral_signature"
    assert flagged.severity is Severity.HIGH
    assert flagged.recommended_disposition is Disposition.QUARANTINE
    assert {"spectral_score", "mad_z", "class_id"} <= set(flagged.evidence)

    # Black-box: the check is explicitly unavailable, never a crash or a silent pass.
    loaded = load_dataset(fixture.annotation, "coco")
    wrapper = ModelWrapper.load(fixture.model_path, access_level="black_box")
    try:
        _findings, _risks, summary = scan_training_data(loaded, wrapper)
    finally:
        wrapper.close()
    assert any(
        "trigger_spectral_signature" in item for item in summary.checks_unavailable
    )


# ---------------------------------------------------------------------------
# 4. multi-run diff
# ---------------------------------------------------------------------------
def test_diff_detects_regression_and_exit_codes(tmp_path):
    baseline = _report([], disposition=Disposition.ACCEPT)
    critical = _finding(
        "img_0001", "trigger_spatial_hf", Severity.CRITICAL, Disposition.QUARANTINE
    )
    current = _report([critical], disposition=Disposition.QUARANTINE)

    result = diff_reports(baseline, current)
    assert result["regressed"] is True
    assert result["disposition_transition"] == "ACCEPT -> QUARANTINE"
    assert len(result["new_findings"]) == 1
    assert result["new_critical"] == 1
    assert diff_exit_code(result) == 2

    baseline_path = tmp_path / "baseline.json"
    current_path = tmp_path / "current.json"
    baseline.save(baseline_path)
    current.save(current_path)
    invocation = runner.invoke(
        app,
        ["diff", "--baseline", str(baseline_path), "--current", str(current_path)],
    )
    assert invocation.exit_code == 2, invocation.output

    unchanged = diff_reports(baseline, baseline)
    assert unchanged["regressed"] is False
    assert diff_exit_code(unchanged) == 0

    high = _finding(
        "img_0002", "label_flip_suspicion", Severity.HIGH, Disposition.QUARANTINE
    )
    review = _report([high], disposition=Disposition.REVIEW)
    review_diff = diff_reports(baseline, review)
    assert review_diff["new_high"] == 1
    assert diff_exit_code(review_diff) == 1


# ---------------------------------------------------------------------------
# 5. HTML dossier + SARIF
# ---------------------------------------------------------------------------
def test_html_dossier_offline_and_sarif_schema(fixture):
    loaded = load_dataset(fixture.annotation, "coco")
    victim = loaded.samples[0]
    report = _report(
        [
            _finding(
                victim.sample_id,
                "trigger_spatial_hf",
                Severity.HIGH,
                Disposition.QUARANTINE,
                reason="localised trigger patch",
            ),
            _finding(
                "incoming_dataset",
                "distribution_shift",
                Severity.MEDIUM,
                Disposition.REVIEW,
                module="dist_shift",
                reason="operational drift",
                confidence=0.6,
            ),
            _finding(
                "img_x",
                "near_duplicate_cluster",
                Severity.LOW,
                Disposition.REVIEW,
                reason="duplicate",
                confidence=0.7,
            ),
        ],
        disposition=Disposition.QUARANTINE,
        modules=[ModuleSummary(module="data_integrity", status="ok", confidence=0.9)],
    )

    dossier = render_html_report(report, loaded)
    assert "http://" not in dossier
    assert "https://" not in dossier
    assert "cv-assure assurance dossier" in dossier
    assert "QUARANTINE" in dossier
    assert "Coverage and limitations" in dossier
    assert "Policy evaluation" in dossier
    assert "data:image/png;base64," in dossier

    sarif = render_sarif_report(report)
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "cv-assure"
    rule_ids = {rule["id"] for rule in run["tool"]["driver"]["rules"]}
    assert run["results"]
    for result in run["results"]:
        assert result["ruleId"] in rule_ids
        assert result["level"] in {"error", "warning", "note"}
    levels = {result["level"] for result in run["results"]}
    assert {"error", "warning", "note"} <= levels


# ---------------------------------------------------------------------------
# 6. backend export endpoints
# ---------------------------------------------------------------------------
def test_backend_export_endpoints(fixture, tmp_path, monkeypatch):
    loaded = load_dataset(fixture.annotation, "coco")
    victim = loaded.samples[0]
    report = _report(
        [
            _finding(
                victim.sample_id,
                "trigger_spatial_hf",
                Severity.HIGH,
                Disposition.QUARANTINE,
            )
        ],
        disposition=Disposition.QUARANTINE,
        subject={
            "dataset": {
                "format": "coco",
                "root": str(loaded.root),
                "annotation_path": str(loaded.annotation_path),
                "samples": len(loaded),
            }
        },
    )
    report_path = tmp_path / "report.json"
    report.save(report_path)
    monkeypatch.setenv("CV_ASSURE_REPORT", str(report_path))

    from fastapi.testclient import TestClient

    from backend.main import create_app

    client = TestClient(create_app())

    html = client.get("/api/export/html")
    assert html.status_code == 200
    assert html.headers["content-type"].startswith("text/html")
    assert "cv-assure assurance dossier" in html.text

    sarif = client.get("/api/export/sarif")
    assert sarif.status_code == 200
    assert "application/sarif+json" in sarif.headers["content-type"]
    assert sarif.json()["version"] == "2.1.0"
