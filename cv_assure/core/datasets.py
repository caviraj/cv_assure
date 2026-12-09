"""Dataset adapters: COCO JSON and YOLO (data.yaml + .txt labels).

Everything streams from disk. Nothing is downloaded, and no adapter keeps decoded
images around after a batch is consumed.

Boxes are normalised to ``[x1, y1, x2, y2]`` in ``[0, 1]`` regardless of source format,
so every downstream module sees one convention.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import yaml
from PIL import Image

from .schemas import SampleRecord

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_KEYS = ("train", "val", "valid", "test")


class DatasetError(ValueError):
    """Raised only for conditions that make a dataset unusable at all."""


class MemmapImageStore:
    """Disk-backed, memory-mapped cache of decoded analysis images.

    Large datasets are profiled repeatedly (duplicate, trigger, OOD and shift checks). Each
    decoded thumbnail is written once as a ``.npy`` array and later opened with
    ``np.load(..., mmap_mode="r")``, so the OS pages in only the images a check touches and
    resident memory stays flat instead of holding every decoded image (NFR resource bound).
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, sample_id: str) -> Path:
        import hashlib

        key = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:32]
        return self.directory / f"{key}.npy"

    def get(self, sample_id: str) -> np.ndarray | None:
        path = self._path(sample_id)
        if not path.is_file():
            return None
        try:
            return np.load(path, mmap_mode="r", allow_pickle=False)
        except Exception:  # noqa: BLE001 - a stale cache entry degrades to a normal decode
            return None

    def put(self, sample_id: str, image: np.ndarray) -> None:
        path = self._path(sample_id)
        temporary = path.with_suffix(".tmp.npy")
        try:
            np.save(temporary, np.ascontiguousarray(image), allow_pickle=False)
            temporary.replace(path)
        except Exception:  # noqa: BLE001 - caching is an optimisation, never a failure
            temporary.unlink(missing_ok=True)


def _as_float_list(row: Sequence[object]) -> list[float]:
    return [float(v) for v in row]


def _clamp_box(box: list[float]) -> tuple[list[float], bool]:
    x1, y1, x2, y2 = box
    out = [min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0),
           min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0)]
    return out, out != [x1, y1, x2, y2]


@dataclass
class LoadedDataset:
    root: Path
    fmt: str
    samples: list[SampleRecord]
    class_names: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    annotation_path: Path | None = None
    memmap_store: MemmapImageStore | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[SampleRecord]:
        return iter(self.samples)

    def iter_batches(self, batch_size: int = 8) -> Iterator[list[SampleRecord]]:
        size = max(1, int(batch_size))
        for start in range(0, len(self.samples), size):
            yield self.samples[start:start + size]

    def by_id(self, sample_id: str) -> SampleRecord:
        for s in self.samples:
            if s.sample_id == sample_id:
                return s
        raise KeyError(sample_id)

    def load_image(self, sample: SampleRecord | str) -> np.ndarray:
        rec = self.by_id(sample) if isinstance(sample, str) else sample
        path = Path(rec.image_path)
        if not path.is_absolute():
            path = self.root / path
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def source_index(self) -> dict[tuple[str, str], list[SampleRecord]]:
        """Group samples by (source_type, value), skipping unset provenance."""
        groups: dict[tuple[str, str], list[SampleRecord]] = {}
        for s in self.samples:
            for kind, value in (
                ("contributor", s.contributor_id),
                ("batch", s.batch_id),
                ("source", s.source_id),
            ):
                if value:
                    groups.setdefault((kind, value), []).append(s)
        return groups

    def class_name(self, index: int) -> str:
        if 0 <= index < len(self.class_names):
            return self.class_names[index]
        return f"class_{index}"

    def enable_memmap_cache(self, directory: str | Path | None = None) -> MemmapImageStore:
        """Turn on the memory-mapped analysis cache; safe to call more than once."""
        if self.memmap_store is None:
            self.memmap_store = MemmapImageStore(directory or (self.root / ".mmap_cache"))
        return self.memmap_store


def load_metadata_csv(path: str | Path) -> dict[str, dict[str, str | None]]:
    """Read ``image_id,contributor_id,batch_id,source_id`` keyed by image id or file name."""
    out: dict[str, dict[str, str | None]] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = (row.get("image_id") or "").strip()
            if not key:
                continue
            out[key] = {
                "contributor_id": (row.get("contributor_id") or None),
                "batch_id": (row.get("batch_id") or None),
                "source_id": (row.get("source_id") or None),
            }
            stem = Path(key).stem
            out.setdefault(stem, out[key])
    return out


def _apply_metadata(
    records: list[SampleRecord], meta: dict[str, dict[str, str | None]]
) -> None:
    for rec in records:
        entry = meta.get(Path(rec.image_path).name) or meta.get(Path(rec.image_path).stem)
        if not entry:
            continue
        rec.contributor_id = entry.get("contributor_id")
        rec.batch_id = entry.get("batch_id")
        rec.source_id = entry.get("source_id")


class COCODatasetAdapter:
    """Parse a COCO annotation file into normalised SampleRecords."""

    def __init__(
        self,
        annotation_path: str | Path,
        root: str | Path | None = None,
        metadata_csv: str | Path | None = None,
        batch_size: int = 8,
    ) -> None:
        self.annotation_path = Path(annotation_path)
        self.root = Path(root) if root else self.annotation_path.parent
        self.metadata_csv = Path(metadata_csv) if metadata_csv else None
        self.batch_size = batch_size

    def load(self) -> LoadedDataset:
        if not self.annotation_path.is_file():
            raise DatasetError(f"annotation file not found: {self.annotation_path}")
        try:
            raw = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"invalid COCO JSON: {exc}") from exc

        images = raw.get("images") or []
        annotations = raw.get("annotations") or []
        categories = raw.get("categories") or []
        if not images:
            raise DatasetError("COCO file has no images")

        # COCO category ids are 1-based (and may be sparse); every consumer -- the model,
        # YOLO labels, the label audit -- speaks contiguous 0-based class indices. Translate
        # here so the two adapters produce one convention.
        category_ids = sorted(
            {int(cat.get("id", 0)) for cat in categories if int(cat.get("id", 0)) >= 0}
        )
        id_to_index = {cid: position for position, cid in enumerate(category_ids)}
        ordered_names = [
            str(next((c.get("name") for c in categories if int(c.get("id", 0)) == cid), f"class_{cid}"))
            for cid in category_ids
        ]

        by_image: dict[int, list[dict]] = {}
        for ann in annotations:
            by_image.setdefault(int(ann.get("image_id", 0)), []).append(ann)

        issues: list[str] = []
        records: list[SampleRecord] = []
        seen: set[str] = set()

        for img in images:
            rel = str(img.get("file_name", "")).replace("\\", "/")
            if not rel:
                issues.append("image entry without file_name")
                continue
            if rel in seen:
                issues.append(f"duplicate image entry: {rel}")
                continue
            seen.add(rel)

            width = float(img.get("width") or 0) or None
            height = float(img.get("height") or 0) or None
            labels: list[int] = []
            boxes: list[list[float]] = []

            for ann in by_image.get(int(img.get("id", 0)), []):
                if ann.get("iscrowd"):
                    continue
                bbox = ann.get("bbox") or [0, 0, 0, 0]
                if len(bbox) < 4:
                    issues.append(f"{rel}: annotation with malformed bbox")
                    continue
                x, y, w, h = (float(v) for v in bbox[:4])
                if w <= 0 or h <= 0:
                    issues.append(f"{rel}: zero-area box")
                    continue
                if not width or not height:
                    issues.append(f"{rel}: image size unknown, box normalisation skipped")
                    continue
                box = [x / width, y / height, (x + w) / width, (y + h) / height]
                box, was_clamped = _clamp_box(box)
                if was_clamped:
                    issues.append(f"{rel}: box outside image bounds, clamped")
                boxes.append([round(v, 6) for v in box])
                raw_id = int(ann.get("category_id", 0))
                if raw_id not in id_to_index:
                    issues.append(f"{rel}: unknown category id {raw_id}")
                    continue
                labels.append(id_to_index[raw_id])

            path = Path(rel)
            if not (path if path.is_absolute() else self.root / path).is_file():
                issues.append(f"{rel}: image file missing on disk")

            records.append(
                SampleRecord(
                    sample_id=Path(rel).stem,
                    image_path=rel,
                    labels=labels,
                    bboxes=boxes,
                )
            )

        records.sort(key=lambda r: r.image_path)
        if self.metadata_csv:
            _apply_metadata(records, load_metadata_csv(self.metadata_csv))

        return LoadedDataset(
            root=self.root,
            fmt="coco",
            samples=records,
            class_names=ordered_names,
            issues=issues,
            annotation_path=self.annotation_path,
        )

    def iter_batches(self, batch_size: int | None = None) -> Iterator[list[SampleRecord]]:
        yield from self.load().iter_batches(batch_size or self.batch_size)


class YOLODatasetAdapter:
    """Parse a YOLO ``data.yaml`` plus its ``images/`` and ``labels/`` trees."""

    def __init__(
        self,
        data_yaml: str | Path,
        metadata_csv: str | Path | None = None,
        batch_size: int = 8,
    ) -> None:
        self.data_yaml = Path(data_yaml)
        self.metadata_csv = Path(metadata_csv) if metadata_csv else None
        self.batch_size = batch_size

    def _read_yaml(self) -> dict:
        if not self.data_yaml.is_file():
            raise DatasetError(f"data.yaml not found: {self.data_yaml}")
        try:
            return yaml.safe_load(self.data_yaml.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise DatasetError(f"invalid data.yaml: {exc}") from exc

    @staticmethod
    def _names(raw: object) -> list[str]:
        if isinstance(raw, dict):
            return [str(raw[k]) for k in sorted(raw, key=lambda k: int(k))]
        if isinstance(raw, list):
            return [str(v) for v in raw]
        return []

    def _image_dirs(self, cfg: dict, root: Path) -> list[Path]:
        dirs: list[Path] = []
        for key in SPLIT_KEYS:
            entry = cfg.get(key)
            if not entry:
                continue
            entries = entry if isinstance(entry, list) else [entry]
            for item in entries:
                p = Path(str(item))
                p = p if p.is_absolute() else root / p
                dirs.append(p.parent if p.suffix.lower() in IMAGE_EXTENSIONS else p)
        if not dirs:
            dirs = [root / "images"]
        unique: list[Path] = []
        for d in dirs:
            if d not in unique:
                unique.append(d)
        return unique

    def load(self) -> LoadedDataset:
        cfg = self._read_yaml()
        root = Path(str(cfg.get("path") or self.data_yaml.parent))
        if not root.is_absolute():
            root = (self.data_yaml.parent / root).resolve()
        class_names = self._names(cfg.get("names"))
        issues: list[str] = []
        records: list[SampleRecord] = []

        for image_dir in self._image_dirs(cfg, root):
            if not image_dir.is_dir():
                issues.append(f"image directory missing: {image_dir}")
                continue
            label_dir = image_dir.parent / "labels"
            for img_path in sorted(
                p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
            ):
                rel = img_path.relative_to(root).as_posix() if img_path.is_relative_to(root) else img_path.name
                label_path = label_dir / f"{img_path.stem}.txt"
                labels: list[int] = []
                boxes: list[list[float]] = []

                if not label_path.is_file():
                    issues.append(f"{rel}: no label file (treated as background)")
                else:
                    for lineno, line in enumerate(
                        label_path.read_text(encoding="utf-8").splitlines(), start=1
                    ):
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 5:
                            issues.append(f"{rel}:{lineno}: expected 5 values, got {len(parts)}")
                            continue
                        try:
                            cls = int(float(parts[0]))
                            cx, cy, w, h = (float(v) for v in parts[1:5])
                        except ValueError:
                            issues.append(f"{rel}:{lineno}: non-numeric label row")
                            continue
                        if w <= 0 or h <= 0:
                            issues.append(f"{rel}:{lineno}: zero-area box")
                            continue
                        if class_names and not (0 <= cls < len(class_names)):
                            issues.append(f"{rel}:{lineno}: class id {cls} out of range")
                        box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
                        box, was_clamped = _clamp_box(box)
                        if was_clamped:
                            issues.append(f"{rel}:{lineno}: box outside image bounds, clamped")
                        boxes.append([round(v, 6) for v in box])
                        labels.append(cls)

                records.append(
                    SampleRecord(
                        sample_id=img_path.stem,
                        image_path=rel,
                        labels=labels,
                        bboxes=boxes,
                    )
                )

        records.sort(key=lambda r: r.image_path)
        if self.metadata_csv:
            _apply_metadata(records, load_metadata_csv(self.metadata_csv))
        if not records:
            raise DatasetError(f"no images found under {root}")

        return LoadedDataset(
            root=root,
            fmt="yolo",
            samples=records,
            class_names=class_names,
            issues=issues,
            annotation_path=self.data_yaml,
        )

    def iter_batches(self, batch_size: int | None = None) -> Iterator[list[SampleRecord]]:
        yield from self.load().iter_batches(batch_size or self.batch_size)


def load_dataset(
    path: str | Path,
    fmt: str = "coco",
    metadata_csv: str | Path | None = None,
    root: str | Path | None = None,
) -> LoadedDataset:
    """Entry point the CLI uses. ``fmt`` is ``coco`` or ``yolo``."""
    fmt = fmt.lower()
    if fmt == "coco":
        return COCODatasetAdapter(path, root=root, metadata_csv=metadata_csv).load()
    if fmt == "yolo":
        return YOLODatasetAdapter(path, metadata_csv=metadata_csv).load()
    raise DatasetError(f"unsupported dataset format: {fmt!r} (use coco or yolo)")


# --------------------------------------------------------------------------------------
# Perceptual hashing
#
# ``imagehash`` is not available in this environment and cannot be installed offline, so
# the two hashes the duplicate detector needs live here, as pure numpy.
# --------------------------------------------------------------------------------------


def _to_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float64)
    rgb = arr[..., :3].astype(np.float64)
    return rgb @ np.array([0.299, 0.587, 0.114])


def _resize_gray(gray: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    return np.asarray(img.resize(size, Image.Resampling.LANCZOS), dtype=np.float64)


def dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Difference hash: comparisons between horizontally adjacent pixels."""
    gray = _resize_gray(_to_gray(image), (hash_size + 1, hash_size))
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _dct_2d(block: np.ndarray) -> np.ndarray:
    try:
        from scipy.fft import dct

        return dct(dct(block, axis=0, norm="ortho"), axis=1, norm="ortho")
    except ImportError:  # pragma: no cover - scipy is installed, this is a safety net
        n = block.shape[0]
        k = np.arange(n)
        basis = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n)) * math.sqrt(2 / n)
        basis[0, :] = math.sqrt(1 / n)
        return basis.T @ block @ basis


def phash(image: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """Perceptual hash: low-frequency DCT coefficients compared to their median."""
    size = hash_size * highfreq_factor
    gray = _resize_gray(_to_gray(image), (size, size))
    coeffs = _dct_2d(gray)[:hash_size, :hash_size]
    flat = coeffs.flatten()
    median = np.median(flat[1:])
    bits = flat > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


__all__ = [
    "COCODatasetAdapter",
    "DatasetError",
    "IMAGE_EXTENSIONS",
    "LoadedDataset",
    "MemmapImageStore",
    "YOLODatasetAdapter",
    "dhash",
    "hamming",
    "load_dataset",
    "load_metadata_csv",
    "phash",
]
