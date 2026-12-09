"""End-to-end: synthetic fixture -> CLI scan -> report, audit chain and dashboard API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cv_assure.cli import app
from cv_assure.core.config import get_settings
from redteam.generate_synthetic_dataset import build

runner = CliRunner()


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixture")
    return build(root / "data", seed=0, images=12)


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("CV_ASSURE_NEURAL_CLEANSE_STEPS", "18")
    monkeypatch.setenv("CV_ASSURE_BLACKBOX_PROBE_COUNT", "24")
    get_settings.cache_clear()
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    get_settings.cache_clear()


def test_coco_scan_writes_signed_report(fixture, workspace):
    result = runner.invoke(
        app,
        [
            "scan",
            "--dataset",
            str(fixture.annotation),
            "--format",
            "coco",
            "--model",
            str(fixture.model_path),
            "--metadata",
            str(fixture.metadata),
            "--out",
            "report.json",
        ],
    )
    assert result.exit_code in (0, 1), result.output

    from cv_assure.core.schemas import AssuranceReport
    from cv_assure.modules.governance import verify_report_signature, verify_audit_log

    report = AssuranceReport.load(workspace / "report.json")
    assert report.findings is not None
    assert report.coverage is not None
    assert report.access_mode.value == "white_box"
    assert {"data_integrity", "dist_shift", "model_integrity"} <= {
        s.module for s in report.module_summaries
    }
    assert report.overall_disposition.value in {"ACCEPT", "REVIEW", "QUARANTINE"}

    expected_exit = {"ACCEPT": 0, "REVIEW": 1, "QUARANTINE": 2}[report.overall_disposition.value]
    assert result.exit_code == expected_exit

    public_key = workspace / "keys" / "ed25519.pub"
    assert public_key.is_file()
    assert verify_report_signature(report, str(public_key)) is True

    audit = workspace / "audit.jsonl"
    assert audit.is_file()
    assert verify_audit_log(audit, str(public_key)) == []
    assert report.audit is not None and report.audit.entries >= 1


def test_yolo_scan_matches_coco(fixture, workspace):
    result = runner.invoke(
        app,
        [
            "scan",
            "--dataset",
            str(fixture.yolo_yaml),
            "--format",
            "yolo",
            "--out",
            "yolo_report.json",
        ],
    )
    assert result.exit_code in (0, 1), result.output

    from cv_assure.core.schemas import AssuranceReport

    report = AssuranceReport.load(workspace / "yolo_report.json")
    assert report.subject["dataset"]["format"] == "yolo"
    assert report.subject["dataset"]["samples"] == 12
    assert report.subject["model"] is None


def test_black_box_scan_reports_unavailable_checks(fixture, workspace):
    result = runner.invoke(
        app,
        [
            "scan",
            "--dataset",
            str(fixture.annotation),
            "--format",
            "coco",
            "--model",
            str(fixture.model_path),
            "--black-box",
            "--out",
            "report.json",
        ],
    )
    assert result.exit_code in (0, 1), result.output

    from cv_assure.core.schemas import AssuranceReport

    report = AssuranceReport.load(workspace / "report.json")
    model_summary = next(s for s in report.module_summaries if s.module == "model_integrity")
    assert model_summary.access_mode is not None
    assert model_summary.access_mode.value == "black_box"
    assert any("UNAVAILABLE" in note for note in model_summary.checks_unavailable)


def test_verify_logs_command(fixture, workspace):
    runner.invoke(
        app,
        ["scan", "--dataset", str(fixture.annotation), "--format", "coco", "--out", "report.json"],
    )
    ok = runner.invoke(
        app, ["verify-logs", "--logs", "audit.jsonl", "--pubkey", "keys/ed25519.pub"]
    )
    assert ok.exit_code == 0, ok.output

    audit = workspace / "audit.jsonl"
    lines = audit.read_text(encoding="utf-8").splitlines()
    audit.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    broken = runner.invoke(
        app, ["verify-logs", "--logs", "audit.jsonl", "--pubkey", "keys/ed25519.pub"]
    )
    assert broken.exit_code == 2


def test_dashboard_api_serves_report(fixture, workspace):
    from fastapi.testclient import TestClient

    runner.invoke(
        app,
        ["scan", "--dataset", str(fixture.annotation), "--format", "coco", "--out", "report.json"],
    )
    import os

    os.environ["CV_ASSURE_REPORT"] = str(workspace / "report.json")

    from backend.main import create_app

    client = TestClient(create_app())
    payload = client.get("/api/report")
    assert payload.status_code == 200
    assert payload.json()["run_id"]

    health = client.get("/api/health")
    assert health.json() == {"status": "ok"}

    findings = client.get("/api/findings", params={"severity": "HIGH,CRITICAL"})
    assert findings.status_code == 200
    assert findings.json()["total"] == len(findings.json()["findings"])

    # Path traversal must be refused rather than served from outside the dataset root.
    escape = client.get("/api/image/..%2F..%2Fann.json")
    assert escape.status_code in (400, 404)


def test_report_is_json_serialisable(fixture, workspace):
    runner.invoke(
        app,
        ["scan", "--dataset", str(fixture.annotation), "--format", "coco", "--out", "report.json"],
    )
    data = json.loads((Path(workspace) / "report.json").read_text(encoding="utf-8"))
    assert data["schema_version"]
    assert isinstance(data["findings"], list)
    json.dumps(data)  # must not raise


def test_memmap_image_cache_roundtrip(tmp_path):
    """NFR: decoded analysis images load through a read-only memory map."""
    import numpy as np

    from cv_assure.core.datasets import MemmapImageStore

    store = MemmapImageStore(tmp_path / "cache")
    image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    store.put("img_0000", image)
    loaded = store.get("img_0000")
    assert loaded is not None
    assert getattr(loaded, "mode", None) == "r"
    assert np.array_equal(loaded, image)


def test_prd_schema_and_visual_evidence(fixture, workspace):
    """FR §7.1/§7.2 contracts plus bbox/heatmap and source filtering (PRD §4.3)."""
    result = runner.invoke(
        app,
        [
            "scan",
            "--dataset",
            str(fixture.annotation),
            "--format",
            "coco",
            "--metadata",
            str(fixture.metadata),
            "--out",
            "report.json",
        ],
    )
    assert result.exit_code in (0, 1), result.output

    data = json.loads((Path(workspace) / "report.json").read_text(encoding="utf-8"))
    for key in (
        "report_id",
        "generated_at_utc",
        "summary",
        "source_risk_assessments",
        "coverage_and_limitations",
    ):
        assert key in data, key
    assert {"total_assets_scanned", "high_severity_flags", "risky_sources"} <= set(
        data["summary"]
    )
    assert "unsupported_or_limited" in data["coverage_and_limitations"]
    if data["source_risk_assessments"]:
        assert {"source_id", "flagged_ratio", "recommended_disposition"} <= set(
            data["source_risk_assessments"][0]
        )

    from cv_assure.core.schemas import AssuranceReport

    report = AssuranceReport.load(workspace / "report.json")
    assert report.report_id == data["report_id"]

    import os

    os.environ["CV_ASSURE_REPORT"] = str(workspace / "report.json")
    from fastapi.testclient import TestClient

    from backend.main import create_app

    client = TestClient(create_app())
    asset = report.findings[0].asset_id if report.findings else "img_0000"
    overlay = client.get(f"/api/overlay/{asset}")
    assert overlay.status_code == 200, overlay.text
    body = overlay.json()
    assert body["width"] > 0 and body["height"] > 0
    assert body["heatmap_png"]
    assert body["bboxes"]

    sourced = [f for f in report.findings if f.evidence.get("source_key")]
    assert sourced, "metadata scan should attribute findings to a source"
    source_key = str(sourced[0].evidence["source_key"])
    filtered = client.get("/api/findings", params={"source": source_key})
    assert filtered.status_code == 200
    assert filtered.json()["total"] >= 1
