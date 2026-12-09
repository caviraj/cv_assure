"""FastAPI routes for the analyst dashboard.

Localhost-only by construction: the CLI refuses to bind anything else, and path handling
resolves every request against the dataset root before touching the filesystem.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from cv_assure.core.schemas import AssuranceReport, Disposition

router = APIRouter(prefix="/api")


def _report_path() -> Path:
    env = os.environ.get("CV_ASSURE_REPORT")
    if env:
        return Path(env)
    return Path("report.json")


def load_report() -> AssuranceReport:
    path = _report_path()
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"report not found: {path}")
    try:
        return AssuranceReport.load(path)
    except Exception as exc:  # malformed report is a client-visible error, not a 500
        raise HTTPException(status_code=422, detail=f"invalid report: {exc}") from exc


@router.get("/report")
def get_report() -> dict[str, Any]:
    return load_report().model_dump(mode="json")


@router.get("/findings")
def get_findings(
    severity: str | None = Query(None),
    module: str | None = Query(None),
    category: str | None = Query(None),
    source: str | None = Query(None),
) -> dict[str, Any]:
    report = load_report()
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
def get_sources() -> dict[str, Any]:
    report = load_report()
    risks = sorted(report.source_risks, key=lambda r: -r.risk_score)
    return {"total": len(risks), "sources": [r.model_dump(mode="json") for r in risks]}


@router.get("/export/html", response_class=HTMLResponse)
def export_html() -> HTMLResponse:
    """Self-contained executive dossier for the current report."""
    report = load_report()
    dataset = None
    try:
        root = _dataset_root(report)
        info = report.subject.get("dataset") or {}
        annotation = info.get("annotation_path")
        fmt = str(info.get("format", "coco"))
        if root is not None and annotation:
            from cv_assure.core.datasets import load_dataset

            dataset = load_dataset(annotation, fmt, root=root)
    except Exception:  # noqa: BLE001 - thumbnails are optional; the dossier still renders
        dataset = None

    from cv_assure.modules.exporters import render_html_report

    return HTMLResponse(render_html_report(report, dataset))


@router.get("/export/sarif", response_class=JSONResponse)
def export_sarif() -> JSONResponse:
    """SARIF 2.1.0 view of the current report."""
    from cv_assure.modules.exporters import render_sarif_report

    return JSONResponse(
        render_sarif_report(load_report()), media_type="application/sarif+json"
    )


def _dataset_root(report: AssuranceReport) -> Path | None:
    raw = (report.subject.get("dataset") or {}).get("root")
    if not raw:
        return None
    root = Path(str(raw)).resolve()
    return root if root.is_dir() else None


def _resolve_sample(
    report: AssuranceReport, asset_id: str
) -> tuple[Any, Path] | None:
    """Return ``(SampleRecord, image_path)`` for an asset, refusing traversal."""
    root = _dataset_root(report)
    if root is None:
        return None
    annotation = (report.subject.get("dataset") or {}).get("annotation_path")
    fmt = (report.subject.get("dataset") or {}).get("format", "coco")
    from cv_assure.core.datasets import load_dataset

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
def get_image(asset_id: str) -> FileResponse:
    """Serve one sample image, refusing anything that escapes the dataset root."""
    resolved = _resolve_sample(load_report(), asset_id)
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
def get_overlay(asset_id: str) -> dict[str, Any]:
    """Bounding boxes and a high-frequency heatmap for the finding detail panel."""
    report = load_report()
    resolved = _resolve_sample(report, asset_id)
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
def post_disposition(request: DispositionRequest) -> dict[str, Any]:
    """Record an analyst override in the tamper-evident audit log."""
    from cv_assure.core.config import get_settings
    from cv_assure.modules.governance import AuditLogger
    from cv_assure.modules.provenance import load_private_key, public_key_b64

    settings = get_settings()
    log_path = Path(settings.audit_log_path)
    private_key = None
    pub = None
    key_path = Path(settings.key_path)
    if key_path.is_file():
        private_key = load_private_key(key_path)
        pub = public_key_b64(private_key.public_key())

    logger = AuditLogger(log_path, private_key=private_key, public_key_b64=pub)
    entry = logger.append(
        "disposition",
        {
            "asset_id": request.asset_id,
            "disposition": request.disposition.value,
            "note": request.note,
            "analyst": request.analyst,
        },
    )
    return {"entry_id": entry.entry_id, "entry_hash": entry.entry_hash}


@router.get("/audit/verify")
def get_audit_verify() -> dict[str, Any]:
    from cv_assure.core.config import get_settings
    from cv_assure.modules.governance import verify_audit_log

    settings = get_settings()
    path = Path(settings.audit_log_path)
    if not path.is_file():
        return {"ok": False, "detail": "no audit log", "findings": []}

    key = None
    if Path(settings.public_key_path).is_file():
        key = str(settings.public_key_path)
    findings = verify_audit_log(path, key)
    return {
        "ok": not findings,
        "findings": [f.model_dump(mode="json") for f in findings],
    }


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
