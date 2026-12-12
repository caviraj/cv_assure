"""Automated verification for the full-parity online/self-hosted web platform."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from cv_assure.core.config import get_settings
from redteam.generate_synthetic_dataset import Fixture, build
from redteam.inject_trigger import inject


def _authenticate(client, email: str = "analyst@example.com") -> None:
    """Create an account and carry its session cookie on the test client."""
    response = client.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": "correct-horse-battery-staple",
            "name": "Assurance Analyst",
            "organization": "Acme Security",
        },
    )
    assert response.status_code == 200, response.text


def _zip_directory(directory: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            zf.write(path, arcname=path.relative_to(directory).as_posix())
    return buf.getvalue()


@pytest.fixture(scope="module")
def poisoned_coco_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("online_fixture")
    clean = build(root / "clean", seed=0, images=36)
    inject(clean, root / "poisoned", seed=0)
    return Fixture(
        root=root / "poisoned",
        coco_dir=root / "poisoned" / "coco",
        yolo_dir=root / "poisoned" / "yolo",
        dataset_dir=root / "poisoned" / "model",
    )


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    get_settings.cache_clear()
    monkeypatch.delenv("CV_ASSURE_REPORT", raising=False)
    monkeypatch.setenv("CV_ASSURE_PUBLIC_MODE", "1")
    monkeypatch.setenv("CV_ASSURE_MAX_UPLOAD_MB", "100")
    monkeypatch.setenv("CV_ASSURE_NEURAL_CLEANSE_STEPS", "18")
    monkeypatch.setenv("CV_ASSURE_BLACKBOX_PROBE_COUNT", "24")
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    get_settings.cache_clear()


def test_empty_boot_and_status(isolated_env):
    with TestClient(create_app()) as client:
        resp = client.get("/api/status")
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["mode"] == "online"
        assert data["version"] == "2.0.0"
        assert data["has_report"] is False
        assert data["max_upload_mb"] == 100


def test_full_upload_scan_pipeline(poisoned_coco_fixture, isolated_env):
    zip_bytes = _zip_directory(poisoned_coco_fixture.coco_dir)
    model_bytes = poisoned_coco_fixture.model_path.read_bytes()

    with TestClient(create_app()) as client:
        _authenticate(client)
        scan_resp = client.post(
            "/api/scan",
            data={"format": "coco", "black_box": "false", "seed": "0"},
            files={
                "dataset_zip": ("coco_dataset.zip", zip_bytes, "application/zip"),
                "model_file": ("model.pt", model_bytes, "application/octet-stream"),
            },
        )
        assert scan_resp.status_code == 200, scan_resp.text
        scan_body = scan_resp.json()
        assert scan_body["run_id"]
        assert scan_body["overall_disposition"] in {"ACCEPT", "REVIEW", "QUARANTINE"}
        assert scan_body["signature"] is not None

        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["has_report"] is True

        report_resp = client.get("/api/report")
        assert report_resp.status_code == 200
        assert report_resp.json()["run_id"] == scan_body["run_id"]

        findings_resp = client.get("/api/findings")
        assert findings_resp.status_code == 200
        assert findings_resp.json()["total"] >= 1
        assert len(findings_resp.json()["findings"]) == findings_resp.json()["total"]

        sources_resp = client.get("/api/sources")
        assert sources_resp.status_code == 200
        assert sources_resp.json()["total"] >= 1

        audit_resp = client.get("/api/audit/verify")
        assert audit_resp.status_code == 200
        assert audit_resp.json()["ok"] is True

        bundle_resp = client.get("/api/export/bundle")
        assert bundle_resp.status_code == 200
        assert bundle_resp.headers["content-type"].startswith("application/zip")
        with zipfile.ZipFile(io.BytesIO(bundle_resp.content)) as zf:
            names = set(zf.namelist())
            assert {"report.json", "audit.jsonl", "audit.jsonl.head", "ed25519.pub"} <= names


def test_upload_rejects_zip_slip(isolated_env):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", b"traversal")

    with TestClient(create_app()) as client:
        _authenticate(client)
        resp = client.post(
            "/api/scan",
            data={"format": "coco"},
            files={"dataset_zip": ("evil.zip", buf.getvalue(), "application/zip")},
        )
        assert resp.status_code == 400
        assert "traversal" in resp.json()["detail"].lower() or ".." in resp.json()["detail"]


def test_remediate_endpoint_returns_clean_zip(poisoned_coco_fixture, isolated_env):
    zip_bytes = _zip_directory(poisoned_coco_fixture.coco_dir)
    model_bytes = poisoned_coco_fixture.model_path.read_bytes()

    with TestClient(create_app()) as client:
        _authenticate(client)
        scan_resp = client.post(
            "/api/scan",
            data={"format": "coco", "seed": "0"},
            files={
                "dataset_zip": ("coco_dataset.zip", zip_bytes, "application/zip"),
                "model_file": ("model.pt", model_bytes, "application/octet-stream"),
            },
        )
        assert scan_resp.status_code == 200, scan_resp.text

        rem_resp = client.post(
            "/api/remediate",
            json={"exclude_dispositions": ["QUARANTINE"], "exclude_sources": []},
        )
        assert rem_resp.status_code == 200, rem_resp.text
        assert rem_resp.headers["content-type"].startswith("application/zip")

        with zipfile.ZipFile(io.BytesIO(rem_resp.content)) as zf:
            names = set(zf.namelist())
            assert "remediation_manifest.json" in names
            assert "ann.json" in names
            manifest = json.loads(zf.read("remediation_manifest.json").decode("utf-8"))
            assert manifest["original_count"] == 36
            assert manifest["clean_count"] < 36
            assert manifest.get("signature_ed25519")

        # Audit chain remains intact after remediation event is appended.
        audit_resp = client.get("/api/audit/verify")
        assert audit_resp.status_code == 200
        assert audit_resp.json()["ok"] is True


def test_signup_signin_session_flow(isolated_env):
    credentials = {
        "email": "owner@example.com",
        "password": "correct-horse-battery-staple",
        "name": "Owner",
        "organization": "Acme Security",
    }
    with TestClient(create_app()) as client:
        # Hosted mode refuses data endpoints until a session exists.
        assert client.get("/api/report").status_code == 401

        signup = client.post("/api/auth/signup", json=credentials)
        assert signup.status_code == 200, signup.text
        assert signup.json()["user"]["email"] == "owner@example.com"

        me = client.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["user"]["name"] == "Owner"
        assert me.json()["auth_required"] is True

        # Duplicate registration is rejected without leaking the stored hash.
        duplicate = client.post("/api/auth/signup", json=credentials)
        assert duplicate.status_code == 409
        assert "password" not in duplicate.json()["detail"].lower()

        assert client.post("/api/auth/signout").status_code == 200
        assert client.get("/api/auth/me").json()["user"] is None

        wrong = client.post(
            "/api/auth/signin",
            json={"email": credentials["email"], "password": "wrong-password"},
        )
        assert wrong.status_code == 401

        signin = client.post(
            "/api/auth/signin",
            json={
                "email": credentials["email"],
                "password": credentials["password"],
            },
        )
        assert signin.status_code == 200, signin.text
        assert client.get("/api/auth/me").json()["user"]["email"] == "owner@example.com"


def test_diff_endpoint_compares_reports(poisoned_coco_fixture, isolated_env):
    zip_bytes = _zip_directory(poisoned_coco_fixture.coco_dir)

    with TestClient(create_app()) as client:
        _authenticate(client)
        scan_resp = client.post(
            "/api/scan",
            data={"format": "coco", "seed": "0"},
            files={"dataset_zip": ("coco_dataset.zip", zip_bytes, "application/zip")},
        )
        assert scan_resp.status_code == 200, scan_resp.text
        baseline_bytes = json.dumps(scan_resp.json()).encode("utf-8")

        diff_resp = client.post(
            "/api/diff",
            files={"baseline_report": ("baseline.json", baseline_bytes, "application/json")},
        )
        assert diff_resp.status_code == 200, diff_resp.text
        diff_body = diff_resp.json()
        assert "disposition_transition" in diff_body
        assert diff_body["regressed"] is False
        assert "severity_delta" in diff_body
        assert all(v == 0 for v in diff_body["severity_delta"].values())
