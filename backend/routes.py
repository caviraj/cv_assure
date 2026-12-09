"""FastAPI routes for the cv-assure production platform (online + air-gapped local).

Handles full-parity dataset/model scanning, atomic remediation exports, regression
diffing, cryptographic bundle exports, and visual evidence overlays.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from cv_assure.core.config import Settings, get_settings, seed_everything
from cv_assure.core.datasets import DatasetError, load_dataset
from cv_assure.core.models import ModelError, ModelWrapper
from cv_assure.core.schemas import (
    AccessLevel,
    AssuranceReport,
    Disposition,
    Finding,
    ModuleSummary,
    Severity,
)

router = APIRouter(prefix="/api")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = REPO_ROOT / "policies" / "default_strict.yaml"
MAX_ARCHIVE_FILES = 500


@dataclass
class ScanSession:
    """Tracks the active scan workspace and cleans up superseded temp directories."""

    workspace: Path | None = None
    report_path: Path | None = None
    audit_log_path: Path | None = None
    key_path: Path | None = None
    public_key_path: Path | None = None
    dataset_annotation: Path | None = None
    dataset_format: str | None = None
    dataset_root: Path | None = None
    metadata_csv: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def activate(
        self,
        *,
        workspace: Path,
        report_path: Path,
        audit_log_path: Path,
        key_path: Path,
        public_key_path: Path,
        dataset_annotation: Path,
        dataset_format: str,
        dataset_root: Path,
        metadata_csv: Path | None,
    ) -> None:
        with self.lock:
            old_workspace = self.workspace
            self.workspace = workspace
            self.report_path = report_path
            self.audit_log_path = audit_log_path
            self.key_path = key_path
            self.public_key_path = public_key_path
            self.dataset_annotation = dataset_annotation
            self.dataset_format = dataset_format
            self.dataset_root = dataset_root
            self.metadata_csv = metadata_csv
        if old_workspace is not None and old_workspace != workspace:
            shutil.rmtree(old_workspace, ignore_errors=True)

    def cleanup(self) -> None:
        with self.lock:
            workspace = self.workspace
            self.workspace = None
            self.report_path = None
            self.audit_log_path = None
            self.key_path = None
            self.public_key_path = None
            self.dataset_annotation = None
            self.dataset_format = None
            self.dataset_root = None
            self.metadata_csv = None
        if workspace is not None:
            shutil.rmtree(workspace, ignore_errors=True)


def _get_session(request: Request) -> ScanSession:
    session = getattr(request.app.state, "cv_session", None)
    if session is None:
        session = ScanSession()
        request.app.state.cv_session = session
    return session


def _is_public_mode() -> bool:
    return os.environ.get("CV_ASSURE_PUBLIC_MODE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _max_upload_mb() -> int:
    raw = os.environ.get("CV_ASSURE_MAX_UPLOAD_MB", "100").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 100
    return max(1, value)


def _active_report_path(request: Request) -> Path:
    session = _get_session(request)
    if session.report_path is not None:
        return session.report_path
    env = os.environ.get("CV_ASSURE_REPORT")
    if env:
        return Path(env)
    return Path("report.json")


def _active_audit_paths(request: Request) -> tuple[Path, Path | None, Path | None]:
    session = _get_session(request)
    if session.report_path is not None and session.audit_log_path is not None:
        return session.audit_log_path, session.key_path, session.public_key_path
    settings = get_settings()
    return (
        Path(settings.audit_log_path),
        Path(settings.key_path),
        Path(settings.public_key_path),
    )


def load_report(request: Request) -> AssuranceReport:
    path = _active_report_path(request)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"report not found: {path}")
    try:
        return AssuranceReport.load(path)
    except Exception as exc:  # malformed report is a client-visible error, not a 500
        raise HTTPException(status_code=422, detail=f"invalid report: {exc}") from exc


async def _read_upload_bounded(
    upload: UploadFile, max_bytes: int, running_total: int
) -> tuple[bytes, int]:
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if running_total + size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds {_max_upload_mb()} MB limit",
            )
        chunks.append(chunk)
    return b"".join(chunks), running_total + size


def _safe_extract_zip(
    zip_bytes: bytes,
    dest_dir: Path,
    *,
    max_files: int = MAX_ARCHIVE_FILES,
    max_uncompressed_bytes: int = 1024 * 1024 * 1024,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail=f"Invalid zip archive: {exc}") from exc

    with zf_ctx as zf:
        members: list[tuple[zipfile.ZipInfo, Path]] = []
        file_count = 0
        total_uncompressed = 0

        for info in zf.infolist():
            raw_name = info.filename
            if "\x00" in raw_name:
                raise HTTPException(status_code=400, detail="Invalid null byte in archive path")
            # Reject symlinks embedded in zip metadata
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise HTTPException(status_code=400, detail=f"Symlinks not allowed: {raw_name}")
            if raw_name.startswith(("/", "\\")) or (
                len(raw_name) >= 2 and raw_name[1] == ":"
            ):
                raise HTTPException(
                    status_code=400, detail=f"Absolute path not allowed in archive: {raw_name}"
                )

            normalised = raw_name.replace("\\", "/")
            parts = [p for p in normalised.split("/") if p not in ("", ".")]
            if any(p == ".." for p in parts):
                raise HTTPException(
                    status_code=400, detail=f"Path traversal not allowed in archive: {raw_name}"
                )
            if not parts:
                continue

            target = (dest_root / PurePosixPath(*parts)).resolve()
            if target != dest_root and not str(target).startswith(str(dest_root) + os.sep):
                raise HTTPException(
                    status_code=400, detail=f"Archive entry escapes workspace: {raw_name}"
                )

            if info.is_dir():
                continue

            file_count += 1
            if file_count > max_files:
                raise HTTPException(
                    status_code=400,
                    detail=f"Archive exceeds maximum of {max_files} files",
                )
            total_uncompressed += max(0, int(info.file_size))
            if total_uncompressed > max_uncompressed_bytes:
                raise HTTPException(
                    status_code=413,
                    detail="Archive uncompressed size exceeds limit",
                )
            members.append((info, target))

        if file_count == 0:
            raise HTTPException(status_code=400, detail="Archive contains no files")

        for info, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _locate_dataset_entry(extract_dir: Path, fmt: str) -> tuple[Path, Path | None]:
    fmt_clean = fmt.lower().strip()
    if fmt_clean not in ("coco", "yolo"):
        raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt!r} (use coco or yolo)")

    def _valid_files(pattern: str) -> list[Path]:
        hits = [
            p
            for p in extract_dir.rglob(pattern)
            if p.is_file() and "__MACOSX" not in p.parts
        ]
        hits.sort(key=lambda p: (len(p.parts), p.as_posix()))
        return hits

    entry: Path | None = None
    if fmt_clean == "coco":
        exact = [p for p in _valid_files("ann.json")]
        if exact:
            entry = exact[0]
        else:
            for candidate in _valid_files("*.json"):
                if candidate.name == "remediation_manifest.json":
                    continue
                try:
                    parsed = json.loads(candidate.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(parsed, dict) and "images" in parsed and "annotations" in parsed:
                    entry = candidate
                    break
        if entry is None:
            raise HTTPException(
                status_code=400,
                detail="No COCO annotation JSON (ann.json) found in uploaded archive",
            )
    else:
        exact = _valid_files("data.yaml") + _valid_files("data.yml")
        if exact:
            entry = exact[0]
        else:
            for candidate in _valid_files("*.yaml") + _valid_files("*.yml"):
                try:
                    parsed = yaml.safe_load(candidate.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(parsed, dict) and ("train" in parsed or "names" in parsed):
                    entry = candidate
                    break
        if entry is None:
            raise HTTPException(
                status_code=400,
                detail="No YOLO data.yaml found in uploaded archive",
            )

    in_archive_meta: Path | None = None
    for candidate in (entry.parent / "metadata.csv", extract_dir / "metadata.csv"):
        if candidate.is_file():
            in_archive_meta = candidate
            break
    return entry, in_archive_meta


def _run_scan_pipeline(
    *,
    workspace: Path,
    dataset_entry: Path,
    fmt: str,
    metadata_path: Path | None,
    reference_entry: Path | None,
    model_path: Path | None,
    model_sha256: str | None,
    policy_path: Path | None,
    black_box: bool,
    seed: int,
) -> tuple[AssuranceReport, Path, Path, Path, Path]:
    from cv_assure.modules.data_integrity import scan_training_data
    from cv_assure.modules.dist_shift import assess_distribution_shift
    from cv_assure.modules.governance import AssuranceReportBuilder, AuditLogger
    from cv_assure.modules.model_integrity import audit_model
    from cv_assure.modules.policy import PolicyError, load_policy
    from cv_assure.modules.provenance import generate_keypair, load_private_key, public_key_b64

    seed_everything(seed)
    run_id = uuid.uuid4().hex[:12]

    audit_path = workspace / "audit.jsonl"
    key_path = workspace / "keys" / "ed25519.pem"
    public_key_path = workspace / "keys" / "ed25519.pub"
    report_path = workspace / "report.json"

    settings = Settings(
        workdir=workspace,
        cache_dir=workspace / ".cv_assure_cache",
        audit_log_path=audit_path,
        key_path=key_path,
        public_key_path=public_key_path,
        report_path=report_path,
        seed=seed,
    )

    try:
        loaded = load_dataset(dataset_entry, fmt, metadata_csv=metadata_path)
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset error: {exc}") from exc

    policy_config = None
    effective_policy = policy_path if policy_path is not None else (
        DEFAULT_POLICY_PATH if DEFAULT_POLICY_PATH.is_file() else None
    )
    if effective_policy is not None:
        try:
            policy_config = load_policy(effective_policy)
        except PolicyError as exc:
            raise HTTPException(status_code=400, detail=f"Policy error: {exc}") from exc

    wrapper: ModelWrapper | None = None
    if model_path is not None:
        try:
            wrapper = ModelWrapper.load(
                model_path, access_level="black_box" if black_box else "white_box"
            )
        except ModelError as exc:
            raise HTTPException(status_code=400, detail=f"Model error: {exc}") from exc

    try:
        findings: list[Finding] = []
        summaries: list[ModuleSummary] = []
        source_risks = []

        ref_loaded = load_dataset(reference_entry, fmt) if reference_entry else None
        if ref_loaded is not None:
            ref_samples = ref_loaded.samples
            incoming = loaded.samples
        else:
            midpoint = max(1, len(loaded.samples) // 2)
            ref_samples, incoming = loaded.samples[:midpoint], loaded.samples[midpoint:]

        try:
            data_findings, source_risks, data_summary = scan_training_data(
                loaded, wrapper, ref_loaded, settings=settings, seed=seed
            )
            findings.extend(data_findings)
            summaries.append(data_summary)
        except Exception as exc:
            summaries.append(
                ModuleSummary(module="data_integrity", status="error", notes=[repr(exc)])
            )

        from dataclasses import replace

        try:
            shift_findings, shift_summary = assess_distribution_shift(
                replace(loaded, samples=list(incoming)),
                replace(loaded, samples=list(ref_samples)),
                wrapper,
                settings=settings,
                seed=seed,
            )
            findings.extend(shift_findings)
            summaries.append(shift_summary)
        except Exception as exc:
            summaries.append(
                ModuleSummary(module="dist_shift", status="error", notes=[repr(exc)])
            )

        if wrapper is not None:
            try:
                model_findings, model_summary = audit_model(
                    wrapper,
                    expected_sha256=(model_sha256 or "").strip() or None,
                    settings=settings,
                    seed=seed,
                )
                findings.extend(model_findings)
                summaries.append(model_summary)
            except Exception as exc:
                summaries.append(
                    ModuleSummary(module="model_integrity", status="error", notes=[repr(exc)])
                )

        generate_keypair(key_path, public_key_path)
        private_key = load_private_key(key_path)
        pub_b64 = public_key_b64(private_key.public_key())

        logger = AuditLogger(audit_path, private_key=private_key, public_key_b64=pub_b64)
        logger.append(
            "scan",
            {
                "run_id": run_id,
                "dataset": str(dataset_entry),
                "model": str(model_path) if model_path else None,
            },
        )

        subject = {
            "dataset": {
                "format": loaded.fmt,
                "root": str(loaded.root),
                "annotation_path": str(loaded.annotation_path) if loaded.annotation_path else None,
                "samples": len(loaded.samples),
                "classes": loaded.class_names[:64],
                "has_provenance": any(s.has_provenance for s in loaded.samples),
                "issues": loaded.issues[:50],
            },
            "model": None
            if wrapper is None
            else {
                "path": str(wrapper.path),
                "format": wrapper.fmt,
                "sha256": wrapper.get_weight_digest(),
                "access_mode": wrapper.access_mode,
            },
            "seed": seed,
        }

        order = {"error": 0, "unavailable": 1, "partial": 2, "ok": 3}
        merged_summaries = sorted(summaries, key=lambda s: (order.get(s.status, 9), s.module))

        builder = AssuranceReportBuilder(
            subject=subject,
            access_mode=wrapper.access_level if wrapper else AccessLevel.WHITE_BOX,
            audit_path=str(audit_path),
            policy=policy_config,
        )
        builder.add_findings(findings)
        for summary in merged_summaries:
            builder.add_module_summary(summary)
        builder.add_source_risks(source_risks)

        report = builder.build(run_id=run_id)
        try:
            report = builder.sign(report, private_key)
        except Exception as exc:
            report.findings.append(
                Finding(
                    asset_id="report",
                    category="provenance.signing",
                    severity=Severity.HIGH,
                    confidence=1.0,
                    reason=f"report could not be signed: {exc}",
                    module="governance",
                    recommended_disposition=Disposition.REVIEW,
                )
            )
            report.recount()

        report.save(report_path)
        return report, report_path, audit_path, key_path, public_key_path
    finally:
        if wrapper is not None:
            wrapper.close()


# ---------------------------------------------------------------------------
# Status & Production Scan / Remediate / Diff / Bundle
# ---------------------------------------------------------------------------
@router.get("/status")
def get_status(request: Request) -> dict[str, Any]:
    report_path = _active_report_path(request)
    return {
        "mode": "online" if _is_public_mode() else "offline",
        "version": "2.0.0",
        "has_report": report_path.is_file(),
        "max_upload_mb": _max_upload_mb(),
    }


@router.post("/scan")
async def post_scan(
    request: Request,
    dataset_zip: UploadFile = File(...),
    format: str = Form("coco"),
    model_file: UploadFile | None = File(None),
    model_sha256: str | None = Form(None),
    metadata_csv: UploadFile | None = File(None),
    reference_zip: UploadFile | None = File(None),
    policy_file: UploadFile | None = File(None),
    black_box: bool = Form(False),
    seed: int = Form(0),
) -> dict[str, Any]:
    fmt = format.lower().strip()
    if fmt not in ("coco", "yolo"):
        raise HTTPException(status_code=400, detail="format must be 'coco' or 'yolo'")

    max_bytes = _max_upload_mb() * 1024 * 1024
    total_bytes = 0

    dataset_bytes, total_bytes = await _read_upload_bounded(dataset_zip, max_bytes, total_bytes)
    if not dataset_bytes:
        raise HTTPException(status_code=400, detail="dataset_zip is empty")

    model_bytes: bytes | None = None
    model_filename: str | None = None
    if model_file is not None and model_file.filename:
        model_bytes, total_bytes = await _read_upload_bounded(model_file, max_bytes, total_bytes)
        if model_bytes:
            model_filename = Path(model_file.filename).name

    meta_bytes: bytes | None = None
    if metadata_csv is not None and metadata_csv.filename:
        meta_bytes, total_bytes = await _read_upload_bounded(metadata_csv, max_bytes, total_bytes)

    ref_bytes: bytes | None = None
    if reference_zip is not None and reference_zip.filename:
        ref_bytes, total_bytes = await _read_upload_bounded(reference_zip, max_bytes, total_bytes)

    policy_bytes: bytes | None = None
    policy_filename: str | None = None
    if policy_file is not None and policy_file.filename:
        policy_bytes, total_bytes = await _read_upload_bounded(policy_file, max_bytes, total_bytes)
        if policy_bytes:
            policy_filename = Path(policy_file.filename).name

    workspace = Path(tempfile.mkdtemp(prefix="cv_assure_scan_"))
    try:
        dataset_dir = workspace / "dataset"
        _safe_extract_zip(
            dataset_bytes,
            dataset_dir,
            max_files=MAX_ARCHIVE_FILES,
            max_uncompressed_bytes=max(max_bytes * 10, 500 * 1024 * 1024),
        )
        dataset_entry, in_archive_meta = _locate_dataset_entry(dataset_dir, fmt)

        meta_path: Path | None = None
        if meta_bytes:
            meta_path = workspace / "metadata.csv"
            meta_path.write_bytes(meta_bytes)
        elif in_archive_meta is not None:
            meta_path = in_archive_meta

        reference_entry: Path | None = None
        if ref_bytes:
            ref_dir = workspace / "reference"
            _safe_extract_zip(
                ref_bytes,
                ref_dir,
                max_files=MAX_ARCHIVE_FILES,
                max_uncompressed_bytes=max(max_bytes * 10, 500 * 1024 * 1024),
            )
            reference_entry, _ = _locate_dataset_entry(ref_dir, fmt)

        model_path: Path | None = None
        if model_bytes and model_filename:
            suffix = Path(model_filename).suffix.lower()
            if suffix not in (".pt", ".pth", ".onnx"):
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported model extension (expected .pt, .pth, or .onnx)",
                )
            model_dir = workspace / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / model_filename
            model_path.write_bytes(model_bytes)

        policy_path: Path | None = None
        if policy_bytes and policy_filename:
            policy_dir = workspace / "policy"
            policy_dir.mkdir(parents=True, exist_ok=True)
            policy_path = policy_dir / policy_filename
            policy_path.write_bytes(policy_bytes)

        report, report_path, audit_path, key_path, public_key_path = await run_in_threadpool(
            _run_scan_pipeline,
            workspace=workspace,
            dataset_entry=dataset_entry,
            fmt=fmt,
            metadata_path=meta_path,
            reference_entry=reference_entry,
            model_path=model_path,
            model_sha256=model_sha256,
            policy_path=policy_path,
            black_box=black_box,
            seed=seed,
        )

        session = _get_session(request)
        session.activate(
            workspace=workspace,
            report_path=report_path,
            audit_log_path=audit_path,
            key_path=key_path,
            public_key_path=public_key_path,
            dataset_annotation=dataset_entry,
            dataset_format=fmt,
            dataset_root=dataset_dir,
            metadata_csv=meta_path,
        )
        return report.model_dump(mode="json")
    except Exception:
        shutil.rmtree(workspace, ignore_errors=True)
        raise


class RemediateRequest(BaseModel):
    exclude_dispositions: list[str] = Field(default_factory=lambda: ["QUARANTINE"])
    exclude_sources: list[str] = Field(default_factory=list)


@router.post("/remediate")
def post_remediate(request: Request, body: RemediateRequest) -> Response:
    from cv_assure.modules.provenance import load_private_key
    from cv_assure.modules.remediation import export_clean_dataset

    report = load_report(request)
    valid_dispositions = {"ACCEPT", "REVIEW", "QUARANTINE"}
    cleaned_dispositions: list[str] = []
    for item in body.exclude_dispositions:
        upper = item.strip().upper()
        if upper not in valid_dispositions:
            raise HTTPException(status_code=400, detail=f"Invalid disposition: {item!r}")
        cleaned_dispositions.append(upper)

    session = _get_session(request)
    ds_info = report.subject.get("dataset") or {}
    annotation = session.dataset_annotation or (
        Path(str(ds_info["annotation_path"])) if ds_info.get("annotation_path") else None
    )
    fmt = session.dataset_format or str(ds_info.get("format", "coco"))
    root = _dataset_root(request, report)
    meta_csv = session.metadata_csv

    if annotation is None or not Path(annotation).is_file():
        raise HTTPException(status_code=400, detail="Active dataset annotation path unavailable")

    try:
        loaded = load_dataset(annotation, fmt, metadata_csv=meta_csv, root=root)
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset error: {exc}") from exc

    _, key_path, _ = _active_audit_paths(request)
    private_key = load_private_key(key_path) if key_path is not None and key_path.is_file() else None

    temp_root = Path(tempfile.mkdtemp(prefix="cv_assure_remediate_"))
    try:
        clean_dir = temp_root / "clean_dataset"
        export_clean_dataset(
            loaded,
            report,
            clean_dir,
            exclude_dispositions=tuple(cleaned_dispositions),
            exclude_sources=list(body.exclude_sources) if body.exclude_sources else None,
            link_mode="copy",
            private_key=private_key,
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(p for p in clean_dir.rglob("*") if p.is_file()):
                zf.write(file_path, arcname=file_path.relative_to(clean_dir).as_posix())
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="cv_assure_clean_dataset.zip"'},
        )
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


@router.post("/diff")
async def post_diff(
    request: Request,
    baseline_report: UploadFile = File(...),
) -> dict[str, Any]:
    from cv_assure.modules.diff import diff_reports

    current = load_report(request)
    max_bytes = _max_upload_mb() * 1024 * 1024
    raw_bytes, _ = await _read_upload_bounded(baseline_report, max_bytes, 0)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="baseline_report is empty")
    try:
        baseline = AssuranceReport.model_validate_json(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid baseline report JSON: {exc}") from exc
    return diff_reports(baseline, current)


@router.get("/export/bundle")
def export_bundle(request: Request) -> Response:
    report_path = _active_report_path(request)
    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="No active report available")

    audit_path, _, public_key_path = _active_audit_paths(request)
    head_path = audit_path.with_name(audit_path.name + ".head")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(report_path, arcname="report.json")
        if audit_path.is_file():
            zf.write(audit_path, arcname="audit.jsonl")
        if head_path.is_file():
            zf.write(head_path, arcname="audit.jsonl.head")
        if public_key_path is not None and public_key_path.is_file():
            zf.write(public_key_path, arcname="ed25519.pub")

    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="cv_assure_audit_bundle.zip"'},
    )


# ---------------------------------------------------------------------------
# Existing Report, Evidence, Audit, and Export Endpoints
# ---------------------------------------------------------------------------
@router.get("/report")
def get_report(request: Request) -> dict[str, Any]:
    return load_report(request).model_dump(mode="json")


@router.get("/findings")
def get_findings(
    request: Request,
    severity: str | None = Query(None),
    module: str | None = Query(None),
    category: str | None = Query(None),
    source: str | None = Query(None),
) -> dict[str, Any]:
    report = load_report(request)
    items = report.findings

    if severity:
        wanted = {s.strip().upper() for s in severity.split(",") if s.strip()}
        items = [f for f in items if f.severity.value in wanted]
    if module:
        items = [f for f in items if f.module == module]
    if category:
        items = [f for f in items if f.category == category]
    if source:
        items = [
            f
            for f in items
            if source in str(f.evidence.get("source_key", ""))
            or source
            in {
                str(f.evidence.get(key, ""))
                for key in ("contributor_id", "batch_id", "source_id")
            }
        ]

    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    items = sorted(items, key=lambda f: (order[f.severity.value], f.asset_id))
    return {"total": len(items), "findings": [f.model_dump(mode="json") for f in items]}


@router.get("/sources")
def get_sources(request: Request) -> dict[str, Any]:
    report = load_report(request)
    risks = sorted(report.source_risks, key=lambda r: -r.risk_score)
    return {"total": len(risks), "sources": [r.model_dump(mode="json") for r in risks]}


@router.get("/export/html", response_class=HTMLResponse)
def export_html(request: Request) -> HTMLResponse:
    """Self-contained executive dossier for the current report."""
    report = load_report(request)
    dataset = None
    try:
        root = _dataset_root(request, report)
        info = report.subject.get("dataset") or {}
        annotation = info.get("annotation_path")
        fmt = str(info.get("format", "coco"))
        if root is not None and annotation:
            dataset = load_dataset(annotation, fmt, root=root)
    except Exception:  # noqa: BLE001 - thumbnails are optional; the dossier still renders
        dataset = None

    from cv_assure.modules.exporters import render_html_report

    return HTMLResponse(render_html_report(report, dataset))


@router.get("/export/sarif", response_class=JSONResponse)
def export_sarif(request: Request) -> JSONResponse:
    """SARIF 2.1.0 view of the current report."""
    from cv_assure.modules.exporters import render_sarif_report

    return JSONResponse(
        render_sarif_report(load_report(request)), media_type="application/sarif+json"
    )


def _dataset_root(request: Request, report: AssuranceReport) -> Path | None:
    raw = (report.subject.get("dataset") or {}).get("root")
    if raw:
        root = Path(str(raw)).resolve()
        if root.is_dir():
            return root
    session = _get_session(request)
    if session.dataset_root is not None and session.dataset_root.is_dir():
        return session.dataset_root.resolve()
    return None


def _resolve_sample(
    request: Request, report: AssuranceReport, asset_id: str
) -> tuple[Any, Path] | None:
    """Return ``(SampleRecord, image_path)`` for an asset, refusing traversal."""
    root = _dataset_root(request, report)
    if root is None:
        return None
    annotation = (report.subject.get("dataset") or {}).get("annotation_path")
    fmt = (report.subject.get("dataset") or {}).get("format", "coco")

    sample = None
    candidate = (root / asset_id).resolve()
    try:
        if annotation:
            loaded = load_dataset(annotation, fmt, root=root)
            sample = loaded.by_id(asset_id)
            candidate = (root / sample.image_path).resolve()
    except Exception:
        sample = None

    if not str(candidate).startswith(str(root) + os.sep) and candidate != root:
        raise HTTPException(status_code=400, detail="path escapes dataset root")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="image not found")
    return sample, candidate


@router.get("/image/{asset_id}")
def get_image(request: Request, asset_id: str) -> FileResponse:
    """Serve one sample image, refusing anything that escapes the dataset root."""
    resolved = _resolve_sample(request, load_report(request), asset_id)
    if resolved is None:
        raise HTTPException(status_code=404, detail="report has no dataset root")
    _sample, candidate = resolved
    return FileResponse(candidate)


def _heatmap_png(rgb: Any) -> str | None:
    """High-frequency energy map as a base64 PNG (no data-URI prefix)."""
    try:
        import base64

        import cv2
        import numpy as np

        gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        energy = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
        high = float(np.percentile(energy, 99.0)) or 1.0
        normalised = np.clip(energy / high, 0.0, 1.0)
        colour = cv2.applyColorMap((normalised * 255).astype(np.uint8), cv2.COLORMAP_JET)
        ok, buffer = cv2.imencode(".png", colour)
        if not ok:
            return None
        return base64.b64encode(buffer.tobytes()).decode("ascii")
    except Exception:  # noqa: BLE001 - visual evidence is best effort
        return None


@router.get("/overlay/{asset_id}")
def get_overlay(request: Request, asset_id: str) -> dict[str, Any]:
    """Bounding boxes and a high-frequency heatmap for the finding detail panel."""
    report = load_report(request)
    resolved = _resolve_sample(request, report, asset_id)
    if resolved is None:
        raise HTTPException(status_code=404, detail="report has no dataset root")
    sample, path = resolved

    import numpy as np
    from PIL import Image

    with Image.open(path) as handle:
        rgb = np.asarray(handle.convert("RGB"), dtype=np.uint8)
    height, width = int(rgb.shape[0]), int(rgb.shape[1])

    boxes: list[dict[str, Any]] = []
    if sample is not None:
        labels = list(getattr(sample, "labels", []) or [])
        for index, box in enumerate(getattr(sample, "bboxes", []) or []):
            if len(box) != 4:
                continue
            label_index = int(labels[index]) if index < len(labels) else -1
            boxes.append(
                {
                    "label": f"class_{label_index}" if label_index >= 0 else "object",
                    "score": None,
                    "bbox": [float(value) for value in box],
                }
            )

    return {
        "asset_id": asset_id,
        "width": width,
        "height": height,
        "bboxes": boxes,
        "heatmap_png": _heatmap_png(rgb),
        "notes": [] if boxes else ["no annotation boxes for this asset"],
    }


class DispositionRequest(BaseModel):
    asset_id: str = Field(min_length=1)
    disposition: Disposition
    note: str = ""
    analyst: str = "local"


@router.post("/disposition")
def post_disposition(request: Request, body: DispositionRequest) -> dict[str, Any]:
    """Record an analyst override in the tamper-evident audit log."""
    from cv_assure.modules.governance import AuditLogger
    from cv_assure.modules.provenance import load_private_key, public_key_b64

    log_path, key_path, _ = _active_audit_paths(request)
    private_key = None
    pub = None
    if key_path is not None and key_path.is_file():
        private_key = load_private_key(key_path)
        pub = public_key_b64(private_key.public_key())

    logger = AuditLogger(log_path, private_key=private_key, public_key_b64=pub)
    entry = logger.append(
        "disposition",
        {
            "asset_id": body.asset_id,
            "disposition": body.disposition.value,
            "note": body.note,
            "analyst": body.analyst,
        },
    )
    return {"entry_id": entry.entry_id, "entry_hash": entry.entry_hash}


@router.get("/audit/verify")
def get_audit_verify(request: Request) -> dict[str, Any]:
    from cv_assure.modules.governance import verify_audit_log

    path, _, public_key_path = _active_audit_paths(request)
    if not path.is_file():
        return {"ok": False, "detail": "no audit log", "findings": []}

    key = str(public_key_path) if public_key_path is not None and public_key_path.is_file() else None
    findings = verify_audit_log(path, key)
    return {
        "ok": not findings,
        "findings": [f.model_dump(mode="json") for f in findings],
    }


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
