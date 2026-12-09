"""Atomic, auditable dataset remediation.

A scan says which assets are unsafe; remediation turns that into a *new* dataset without
ever mutating the original.  Everything is written to a sibling staging directory and moved
into place with one ``os.replace``, so a crash leaves the destination untouched.

The exported COCO/YOLO annotations are rewritten and re-indexed rather than copied
wholesale: a quarantine that leaves dangling ``image_id`` references would make the clean
split unusable.  A signed ``remediation_manifest.json`` records exactly what was removed and
hashes the resulting tree.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Literal

from ..core.datasets import LoadedDataset
from ..core.schemas import AssuranceReport, canonical_json, digest_file, utcnow
from .provenance import load_private_key, public_key_b64

MANIFEST_NAME = "remediation_manifest.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _normalise(path: str) -> str:
    return str(path).replace("\\", "/").lstrip("/")


def _link_or_copy(source: Path, destination: Path, link_mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "hardlink":
        try:
            os.link(source, destination)
            return
        except OSError:
            # Cross-device or a filesystem without hardlinks: copying is always safe.
            pass
    shutil.copy2(source, destination)


def _tree_digest(root: Path, exclude: set[Path]) -> str:
    """SHA-256 over ``relative_path + file_sha256`` for every exported file."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path in exclude:
            continue
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(digest_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _removal_set(
    dataset: LoadedDataset,
    report: AssuranceReport,
    exclude_dispositions: tuple[str, ...],
    exclude_sources: list[str] | None,
) -> tuple[set[str], set[str]]:
    sample_ids = {record.sample_id for record in dataset.samples}
    removed: set[str] = set()
    removed_sources: set[str] = set()
    wanted = {str(value) for value in (exclude_sources or [])}

    for finding in report.findings:
        if (
            finding.recommended_disposition.value in exclude_dispositions
            and finding.asset_id in sample_ids
        ):
            removed.add(finding.asset_id)
        if not wanted:
            continue
        values = {
            str(finding.evidence.get(key))
            for key in ("contributor_id", "batch_id", "source_id", "source_key")
            if finding.evidence.get(key)
        }
        matched = values & wanted
        if matched:
            removed.add(finding.asset_id)
            removed_sources.update(matched)

    if wanted:
        for record in dataset.samples:
            values: set[str] = set()
            for kind, value in (
                ("contributor", record.contributor_id),
                ("batch", record.batch_id),
                ("source", record.source_id),
            ):
                if value:
                    values.add(str(value))
                    values.add(f"{kind}:{value}")
            matched = values & wanted
            if matched:
                removed.add(record.sample_id)
                removed_sources.update(matched)

    # Never report a dataset-level or audit-level asset id as a removed sample.
    return {sample for sample in removed if sample in sample_ids}, removed_sources


def _metadata_rows(dataset: LoadedDataset, keep: list[Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for record in keep:
        rows.append(
            {
                "image_id": _normalise(record.image_path),
                "contributor_id": record.contributor_id or "",
                "batch_id": record.batch_id or "",
                "source_id": record.source_id or "",
            }
        )
    return rows


def _write_metadata(staging: Path, rows: list[dict[str, str]]) -> None:
    with open(staging / "metadata.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["image_id", "contributor_id", "batch_id", "source_id"]
        )
        writer.writeheader()
        writer.writerows(rows)


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:  # noqa: BLE001 - a missing size must not abort the export
        return 0, 0


# ---------------------------------------------------------------------------
# COCO
# ---------------------------------------------------------------------------
def _export_coco(
    dataset: LoadedDataset,
    keep: list[Any],
    staging: Path,
    link_mode: str,
) -> None:
    if dataset.annotation_path is None or not dataset.annotation_path.is_file():
        raise ValueError("COCO export requires the original ann.json path")
    raw = json.loads(dataset.annotation_path.read_text(encoding="utf-8"))

    by_name = {_normalise(image.get("file_name", "")): image for image in raw.get("images") or []}

    images_out: list[dict[str, Any]] = []
    annotations_out: list[dict[str, Any]] = []
    old_to_new: dict[int, int] = {}
    name_to_new: dict[str, int] = {}
    kept_names: set[str] = set()
    next_image_id = 1
    next_annotation_id = 1

    for record in keep:
        name = _normalise(record.image_path)
        source = Path(record.image_path)
        if not source.is_absolute():
            source = dataset.root / source
        if not source.is_file():
            continue
        _link_or_copy(source, staging / name, link_mode)
        kept_names.add(name)

        old = by_name.get(name)
        if old is not None:
            new_image = dict(old)
            old_id = int(old.get("id", 0))
            if old_id:
                old_to_new[old_id] = next_image_id
        else:
            width, height = _image_size(source)
            new_image = {
                "id": next_image_id,
                "file_name": name,
                "width": width,
                "height": height,
            }
        new_image["id"] = next_image_id
        name_to_new[name] = next_image_id
        images_out.append(new_image)
        next_image_id += 1

    for annotation in raw.get("annotations") or []:
        old_id = int(annotation.get("image_id", 0))
        if old_id not in old_to_new:
            continue
        new_annotation = dict(annotation)
        new_annotation["id"] = next_annotation_id
        new_annotation["image_id"] = old_to_new[old_id]
        annotations_out.append(new_annotation)
        next_annotation_id += 1

    categories = raw.get("categories") or [
        {"id": index + 1, "name": name} for index, name in enumerate(dataset.class_names)
    ]
    bundle = {
        "info": raw.get("info", {"description": "cv-assure remediated export"}),
        "licenses": raw.get("licenses", []),
        "images": images_out,
        "annotations": annotations_out,
        "categories": categories,
    }
    (staging / "ann.json").write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    _write_metadata(staging, _metadata_rows(dataset, keep))


# ---------------------------------------------------------------------------
# YOLO
# ---------------------------------------------------------------------------
def _label_source(dataset: LoadedDataset, image_source: Path) -> Path | None:
    candidates = [
        image_source.parent.parent / "labels" / f"{image_source.stem}.txt",
        dataset.root / "labels" / f"{image_source.stem}.txt",
        image_source.with_suffix(".txt"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _export_yolo(
    dataset: LoadedDataset,
    keep: list[Any],
    staging: Path,
    link_mode: str,
) -> None:
    (staging / "images").mkdir(parents=True, exist_ok=True)
    (staging / "labels").mkdir(parents=True, exist_ok=True)

    for record in keep:
        source = Path(record.image_path)
        if not source.is_absolute():
            source = dataset.root / source
        if not source.is_file():
            continue
        _link_or_copy(source, staging / "images" / source.name, link_mode)
        label = _label_source(dataset, source)
        if label is not None:
            shutil.copy2(label, staging / "labels" / f"{source.stem}.txt")

    names = dataset.class_names or []
    lines = ["path: .", "train: images"]
    if names:
        lines.append("names:")
        lines.extend(f"  {index}: {name}" for index, name in enumerate(names))
    (staging / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_metadata(staging, _metadata_rows(dataset, keep))


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------
def _last_public_key(path: Path) -> str | None:
    """Public key of the final entry, or ``None`` for a missing/empty/unreadable log."""
    try:
        last = None
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = line
        if last is None:
            return None
        return json.loads(last).get("public_key")
    except Exception:  # noqa: BLE001 - a malformed log must not abort the export
        return None


def _append_audit(
    manifest: dict[str, Any], private_key: Any, report: AssuranceReport
) -> int | None:
    """Append a remediation event to the configured audit chain.

    The report's own scan log is preferred so remediation extends the same chain.  A
    different signing key than the one that produced the tail is refused rather than
    corrupting an existing chain, and no log is created unless one already exists or
    ``CV_ASSURE_AUDIT_LOG_PATH`` was explicitly configured.
    """
    from ..core.config import get_settings

    settings = get_settings()
    candidates: list[Path] = []
    if report.audit is not None and report.audit.log_path:
        candidates.append(Path(report.audit.log_path))
    candidates.append(Path(settings.audit_log_path))

    existing = next((candidate for candidate in candidates if candidate.is_file()), None)
    if existing is None:
        if "CV_ASSURE_AUDIT_LOG_PATH" not in os.environ:
            return None
        path = Path(settings.audit_log_path)
    else:
        path = existing

    try:
        from .governance import AuditLogger

        key = load_private_key(private_key) if private_key is not None else None
        if existing is not None:
            if key is None:
                # Appending to a signed chain requires the same signer.
                return None
            tail_key = _last_public_key(existing)
            if tail_key is not None and tail_key != public_key_b64(key.public_key()):
                return None
        public = public_key_b64(key.public_key()) if key is not None else None
        logger = AuditLogger(path, private_key=key, public_key_b64=public)
        entry = logger.append(
            "remediation",
            {
                "source_report_id": manifest["source_report_id"],
                "original_count": manifest["original_count"],
                "clean_count": manifest["clean_count"],
                "removed_count": len(manifest["removed_asset_ids"]),
                "clean_dataset_sha256": manifest["clean_dataset_sha256"],
            },
        )
        return entry.entry_id
    except Exception:  # noqa: BLE001 - the export must succeed even if auditing is unavailable
        return None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def export_clean_dataset(
    dataset: LoadedDataset,
    report: AssuranceReport,
    out_dir: str | Path,
    exclude_dispositions: tuple[str, ...] = ("QUARANTINE",),
    exclude_sources: list[str] | None = None,
    link_mode: Literal["copy", "hardlink"] = "copy",
    private_key: Any = None,
) -> dict[str, Any]:
    """Export a sanitised copy of ``dataset`` and return its signed manifest.

    The destination must not exist or must be an empty directory; the export is staged
    beside it and moved into place atomically.
    """
    if link_mode not in ("copy", "hardlink"):
        raise ValueError(f"unsupported link_mode: {link_mode!r}")
    if dataset.fmt not in ("coco", "yolo"):
        raise ValueError(f"unsupported dataset format: {dataset.fmt!r}")

    destination = Path(out_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(f"output path is not a directory: {destination}")
        if any(destination.iterdir()):
            raise FileExistsError(f"output directory is not empty: {destination}")
        destination.rmdir()

    removed_ids, removed_sources = _removal_set(
        dataset, report, tuple(exclude_dispositions), exclude_sources
    )
    keep = [record for record in dataset.samples if record.sample_id not in removed_ids]

    staging = destination.parent / f".{destination.name}.tmp-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        if dataset.fmt == "coco":
            _export_coco(dataset, keep, staging, link_mode)
        else:
            _export_yolo(dataset, keep, staging, link_mode)

        clean_digest = _tree_digest(staging, exclude=set())

        policy_sha = None
        evaluation = report.subject.get("policy_evaluation")
        if isinstance(evaluation, dict):
            policy_sha = evaluation.get("policy_sha256")

        manifest: dict[str, Any] = {
            "source_report_id": report.report_id,
            "policy_sha256": policy_sha,
            "original_count": len(dataset.samples),
            "clean_count": len(keep),
            "removed_asset_ids": sorted(removed_ids),
            "removed_sources": sorted(removed_sources),
            "clean_dataset_sha256": clean_digest,
            "utc_timestamp": utcnow(),
            "format": dataset.fmt,
            "excluded_dispositions": list(exclude_dispositions),
            "link_mode": link_mode,
            "output_dir": str(destination),
        }

        audit_entry_id = _append_audit(manifest, private_key, report)
        if audit_entry_id is not None:
            manifest["audit_entry_id"] = audit_entry_id

        if private_key is not None:
            key = load_private_key(private_key)
            body = {
                name: value
                for name, value in manifest.items()
                if name not in ("signature_ed25519", "public_key")
            }
            manifest["signature_ed25519"] = base64.b64encode(
                key.sign(canonical_json(body))
            ).decode("ascii")
            manifest["public_key"] = public_key_b64(key.public_key())

        (staging / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return manifest


__all__ = ["MANIFEST_NAME", "export_clean_dataset"]
