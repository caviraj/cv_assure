"""Training-data integrity scanning (offline, CPU-only).

Checks, in order:

1. Perceptual near-duplicate clustering (pHash + Hamming, union-find).
2. Annotation geometry (out-of-range / degenerate / mismatched boxes, empty labels), plus
   adapter-reported defects that were normalised away during loading (clamped boxes,
   dropped zero-area boxes, missing files).
3. Class imbalance against an optional clean reference split.
4. Confident-learning-style label auditing against a local model.
5. Out-of-distribution detection: kNN over model embeddings when a white-box model is
   available, otherwise kNN over cheap image statistics.
6. Spatial trigger detection (corner/patch high-frequency energy + FFT band energy),
   per-class activation clustering and Spectral Signatures (SVD) when white-box embeddings
   are available.
7. Source-level risk aggregation by contributor/batch/source.

Design notes
------------
* Everything streams through ``dataset.iter_batches(settings.batch_size)`` and keeps at
  most ``MAX_SCAN_IMAGES`` resized 128x128 RGB images in memory (~19 MB at the cap).
* No detector raises on bad data. A broken image becomes a Finding; a broken model call
  becomes a ``checks_unavailable`` entry.
* All collections are sorted by ``sample_id`` and the RNG is seeded at entry, so two runs
  over the same inputs yield identical findings.
* Thresholds are heuristic and documented next to their constants. They are tuned for
  small-to-medium datasets on a 4-core CPU-only machine, not for scientific precision.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import FastICA, PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ..core.config import Settings, get_settings, seed_everything
from ..core.datasets import LoadedDataset, dhash, hamming, phash
from ..core.models import ModelWrapper
from ..core.schemas import (
    AccessLevel,
    Disposition,
    Finding,
    ModuleSummary,
    SampleRecord,
    Severity,
    SourceRiskAssessment,
)

MODULE = "data_integrity"

# -- work caps ---------------------------------------------------------------------------
MAX_SCAN_IMAGES = 384          # images profiled per dataset (hash/stats/trigger)
MAX_REFERENCE_IMAGES = 128     # images profiled for an external reference split
MAX_MODEL_PROBES = 64          # samples sent through predict_proba for label auditing
MAX_EMBED_SAMPLES = 64         # samples embedded for OOD / activation clustering
MAX_EMPTY_LABEL_PROBES = 24    # unlabelled images re-checked with the model
MAX_FINDINGS_PER_CATEGORY = 64 # hard output cap so a pathological dataset cannot flood
MAX_ACTIVATION_CLASSES = 8     # classes considered for activation clustering
ANALYSIS_SIZE = 128            # square analysis resolution (hash/stats/trigger share it)

# -- duplicate thresholds ----------------------------------------------------------------
# Hamming distance comes from Settings.duplicate_hamming (default 6 of 64 bits).
DUP_PAIR_CONFIDENCE = 0.72
DUP_CONFIDENCE_STEP = 0.05
# pHash is deliberately coarse and drifts on tiny, low-contrast images, so a translation-
# invariant spectral signature backs it up. The FFT magnitude ignores phase (a shift) and
# the mean is removed (a brightness offset), so an augmented copy scores ~0 while distinct
# images stay well above the threshold.
DUP_STRUCTURAL_SIZE = 32       # thumbnail resolution before the FFT
DUP_STRUCTURAL_BAND = 12       # central low-frequency block kept from the magnitude spectrum
DUP_STRUCTURAL_THRESHOLD = 0.03  # mean |delta| between normalised spectral signatures
# Cosine similarity between pre-bundled backbone embeddings (FR-2.1). Conservative because
# tiny low-contrast images compress embeddings; natural photos separate far more cleanly.
DUP_COSINE_THRESHOLD = 0.98

# -- trigger thresholds ------------------------------------------------------------------
# A trigger patch raises *local* high-frequency energy while global FFT energy may barely
# move. Laplacian energy per analysis patch separates a sticker/checkerboard from natural
# edges. The HF floor is a conservative fallback; when the HF distribution is clearly
# bimodal the split is learned from the data itself (see ``_bimodal_gap_threshold``), which
# is what catches a trigger patch smaller than a fixed absolute floor would allow.
TRIGGER_HF_FLOOR = 0.05        # fallback: share of spectral power above 45% of Nyquist
TRIGGER_CORNER_FLOOR = 2.5     # corner patch HF energy / mean patch HF energy
TRIGGER_PATCH_FLOOR = 5.0      # max patch HF energy / mean patch HF energy

# -- OOD / label thresholds --------------------------------------------------------------
OOD_K = 3
OOD_RATIO_MULTIPLIER = 2.5     # distance must exceed 2.5x the reference median...
OOD_P95_MULTIPLIER = 1.5       # ...and 1.5x the reference p95
OOD_MIN_REFERENCE = 4          # below this, kNN OOD is not meaningful
EMBED_PCA_COMPONENTS = 12
LABEL_FLIP_PROB = 0.60         # predicted class must be this confident to call a flip
LABEL_FLIP_MARGIN = 0.30       # ...and beat the given label by this margin
LABEL_LOW_PROB = 0.20          # given-label probability that counts as "no signal"
EMPTY_LABEL_MODEL_PROB = 0.70  # model confidence needed to challenge an empty label
EMPTY_LABEL_MODEL_MARGIN = 0.40
CLASS_IMBALANCE_RATIO = 3.0    # dataset share / reference share
ACTIVATION_MIN_CLASS = 10      # samples per class before clustering is attempted
ACTIVATION_SEPARATION = 2.0    # centroid distance / pooled within-cluster std
ACTIVATION_SILHOUETTE = 0.45   # a real poisoned sub-population is tighter than class noise

# -- spectral signature thresholds -------------------------------------------------------
# Spectral Signatures (Tran et al.): a poisoned sub-population sharing a trigger feature
# creates one dominant direction in the class embedding matrix. Scores are squared
# correlations with that direction; a robust median + k*MAD cut keeps natural class spread
# from tripping the detector.
SPECTRAL_MIN_CLASS = 8          # samples per class before SVD is attempted
SPECTRAL_MAD_THRESHOLD = 3.5    # statistical screen: median + 3.5 * MAD
SPECTRAL_MIN_VARIANCE = 1e-8    # below this the class has no meaningful principal direction
SPECTRAL_MIN_TOP_SINGULAR = 1e-6  # ignore numerically empty matrices
# Effect-size guard.  With ~10 samples per class the MAD is a very noisy scale estimate, so
# a bare 3.5*MAD screen fires on ordinary heavy-tailed class spread (observed on the
# synthetic benchmark: natural outliers at ~9 robust sigma alongside the real poison at
# ~13).  Only a genuinely extreme projection is auto-escalated to HIGH/QUARANTINE; weaker
# candidates are left to the other detectors instead of quarantining clean data.
SPECTRAL_STRONG_Z = 10.0        # robust sigma (1.4826*MAD units) required to flag

_SEV_RANK = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


# =======================================================================================
# Small helpers
# =======================================================================================


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _clamp(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def _r(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _access_level(model: ModelWrapper | None) -> AccessLevel | None:
    """Best-effort access level. Unknown objects without activations are treated as black-box."""
    if model is None:
        return None
    level = getattr(model, "access_level", None)
    if isinstance(level, AccessLevel):
        return level
    if isinstance(level, str):
        try:
            return AccessLevel(level)
        except ValueError:
            pass
    return AccessLevel.WHITE_BOX if hasattr(model, "get_activations") else AccessLevel.BLACK_BOX


def _select_indices(count: int, cap: int) -> tuple[list[int], bool]:
    """Deterministic stride sampling so every region of the dataset is represented."""
    if count <= cap:
        return list(range(count)), False
    stride = math.ceil(count / cap)
    return list(range(0, count, stride))[:cap], True


def _even_subset(ids: list[str], cap: int) -> list[str]:
    ordered = sorted(set(ids))
    if len(ordered) <= cap:
        return ordered
    stride = math.ceil(len(ordered) / cap)
    return ordered[::stride][:cap]


@lru_cache(maxsize=4)
def _hf_mask(size: int) -> np.ndarray:
    freqs = np.fft.fftfreq(size)
    radius = np.hypot(freqs[:, None], freqs[None, :])
    radius = radius / (radius.max() + 1e-12)
    return radius > 0.45


def _load_analysis_image(dataset: LoadedDataset, record: SampleRecord) -> np.ndarray:
    """RGB uint8 at ``ANALYSIS_SIZE``; raises if the file is unreadable."""
    store = getattr(dataset, "memmap_store", None)
    if store is not None:
        cached = store.get(record.sample_id)
        if cached is not None:
            image = np.asarray(cached)
            if image.ndim == 3 and image.shape[2] == 3 and image.shape[0] == ANALYSIS_SIZE:
                return image

    image = np.asarray(dataset.load_image(record), dtype=np.uint8)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] > 3:
        image = image[:, :, :3]
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"unsupported image shape {image.shape}")
    resized = cv2.resize(image, (ANALYSIS_SIZE, ANALYSIS_SIZE), interpolation=cv2.INTER_AREA)
    if store is not None:
        store.put(record.sample_id, resized)
    return resized


def _trigger_metrics(gray: np.ndarray) -> tuple[float, float, float]:
    """(high-frequency power ratio, corner HF ratio, patch HF spike)."""
    size = gray.shape[0]
    centered = gray - float(gray.mean())
    power = np.abs(np.fft.fft2(centered)) ** 2
    mask = _hf_mask(size)
    total = float(power.sum()) + 1e-12
    hf_ratio = float(power[mask].sum() / total)

    # Local high-frequency energy: Laplacian energy per 32x32 patch. Natural edges spread
    # energy across patches; an injected checkerboard/sticker concentrates it in one.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    energy = laplacian * laplacian
    patch = size // 4
    grid = energy.reshape(4, patch, 4, patch).transpose(0, 2, 1, 3).reshape(16, -1)
    patch_energy = grid.mean(axis=1)
    mean_energy = float(patch_energy.mean()) + 1e-9
    patch_spike = float(patch_energy.max() / mean_energy)
    corner_ratio = float(
        max(patch_energy[0], patch_energy[3], patch_energy[12], patch_energy[15])
        / mean_energy
    )
    return hf_ratio, corner_ratio, patch_spike


def _stats_vector(gray: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Cheap 22-D descriptor: acquisition stats + 16-bin intensity histogram."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    value = hsv[..., 2].astype(np.float64) / 255.0
    saturation = hsv[..., 1].astype(np.float64) / 255.0

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())
    noise = float(np.median(np.abs(laplacian - np.median(laplacian))))
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_density = float(np.hypot(gx, gy).mean() / 255.0)

    hist = np.histogram(gray, bins=16, range=(0.0, 255.0))[0].astype(np.float64)
    hist /= max(1.0, float(hist.sum()))

    return np.concatenate(
        [
            np.array(
                [
                    float(value.mean()),
                    float(value.std()),
                    float(saturation.mean()),
                    math.log1p(lap_var),
                    math.log1p(noise),
                    edge_density,
                ]
            ),
            hist,
        ]
    )


@dataclass(frozen=True)
class _ImageProfile:
    sample_id: str
    phash: int
    dhash: int
    spectral: np.ndarray
    stats: np.ndarray
    hf_ratio: float
    corner_hf_ratio: float
    patch_hf_spike: float
    edge_density: float


def _spectral_signature(rgb: np.ndarray) -> np.ndarray:
    """Translation- and brightness-invariant low-frequency FFT magnitude descriptor.

    The magnitude of the Fourier transform is unchanged by a pixel shift, and removing the
    image mean removes the DC term, so a brightness offset disappears too. Two near-copies
    of an image (shifted by a few pixels, brightened) therefore collapse onto the same
    signature while distinct images stay far apart.
    """
    size = DUP_STRUCTURAL_SIZE
    band = DUP_STRUCTURAL_BAND
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    gray = gray - float(gray.mean())
    magnitude = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    center = size // 2
    low = magnitude[center - band // 2:center + band // 2, center - band // 2:center + band // 2]
    flat = low.flatten().astype(np.float32)
    return (flat - float(flat.mean())) / (float(flat.std()) + 1e-6)


def _profile_image(rgb: np.ndarray, sample_id: str) -> _ImageProfile:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    hf_ratio, corner_ratio, patch_spike = _trigger_metrics(gray)
    stats = _stats_vector(gray, rgb)
    return _ImageProfile(
        sample_id=sample_id,
        phash=phash(rgb),
        dhash=dhash(rgb),
        spectral=_spectral_signature(rgb),
        stats=stats,
        hf_ratio=hf_ratio,
        corner_hf_ratio=corner_ratio,
        patch_hf_spike=patch_spike,
        edge_density=float(stats[5]),
    )


def _collect_profiles(
    dataset: LoadedDataset, cap: int, batch_size: int, settings: Settings | None = None
) -> tuple[list[_ImageProfile], dict[str, np.ndarray], bool, list[dict[str, str]]]:
    """Stream the dataset and profile a deterministic stride sample of it."""
    total = len(dataset.samples)
    selected, truncated = _select_indices(total, cap)
    wanted = set(selected)

    if (
        settings is not None
        and getattr(settings, "mmap_images", True)
        and total >= int(getattr(settings, "mmap_min_images", 128))
    ):
        try:
            dataset.enable_memmap_cache(Path(settings.cache_dir) / "images")
        except Exception:  # noqa: BLE001 - a read-only cache dir must not break a scan
            pass

    chosen: list[SampleRecord] = []
    index = 0
    for batch in dataset.iter_batches(batch_size):
        for record in batch:
            if index in wanted:
                chosen.append(record)
            index += 1
    chosen.sort(key=lambda record: record.sample_id)

    profiles: list[_ImageProfile] = []
    cache: dict[str, np.ndarray] = {}
    errors: list[dict[str, str]] = []
    for record in chosen:
        try:
            rgb = _load_analysis_image(dataset, record)
        except Exception as exc:  # noqa: BLE001 - data problems are findings, not crashes
            errors.append(
                {
                    "sample_id": record.sample_id,
                    "image_path": record.image_path,
                    "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                }
            )
            continue
        cache[record.sample_id] = rgb
        profiles.append(_profile_image(rgb, record.sample_id))
    return profiles, cache, truncated, errors


def _image_matrix(profiles: list[_ImageProfile]) -> np.ndarray:
    if not profiles:
        return np.zeros((0, 0), dtype=np.float64)
    return np.stack([profile.stats for profile in profiles]).astype(np.float64)


def _robust_threshold(values: np.ndarray, floor: float, spread: float) -> float:
    if values.size == 0:
        return floor
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) * 1.4826
    return max(floor, median + spread * mad)


def _bimodal_gap_threshold(
    values: np.ndarray,
    *,
    min_gap_fraction: float = 0.5,
    max_upper_fraction: float = 0.4,
    min_samples: int = 6,
) -> float | None:
    """Threshold at the largest gap when the values split into a small, distinct tail.

    Robust MAD thresholds assume a minority of outliers; a trigger that poisons a third of
    the data inflates the MAD and hides the very population being looked for. A clear gap
    between the bulk and a small high-HF tail is direct evidence of two populations, so the
    split is taken from the data. The guard rails (gap large relative to the median, tail a
    minority) stop a smooth, unimodal distribution from being carved up.
    """
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    count = ordered.size
    if count < min_samples:
        return None
    gaps = np.diff(ordered)
    if gaps.size == 0:
        return None
    split = int(np.argmax(gaps))
    gap = float(gaps[split])
    upper = count - (split + 1)
    if upper <= 0 or upper > max_upper_fraction * count:
        return None
    median = float(np.median(ordered))
    if gap < min_gap_fraction * max(median, 1e-9):
        return None
    return float(ordered[split] + gap / 2.0)


def _loo_distances(features: np.ndarray, k: int) -> np.ndarray:
    """Distance to the k-th nearest *other* point, evaluated on the same set."""
    n = len(features)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    neighbours = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=neighbours).fit(features)
    distances, _ = nn.kneighbors(features)
    return distances[:, -1].astype(np.float64)


def _query_distances(query: np.ndarray, reference: np.ndarray, k: int) -> np.ndarray:
    if len(reference) == 0 or len(query) == 0:
        return np.zeros(len(query), dtype=np.float64)
    nn = NearestNeighbors(n_neighbors=min(k, len(reference))).fit(reference)
    distances, _ = nn.kneighbors(query)
    return distances[:, -1].astype(np.float64)


def _ood_threshold(calibration: np.ndarray) -> float:
    """Scale-free threshold derived from leave-one-out reference distances."""
    if calibration.size == 0:
        return float("inf")
    median = float(np.median(calibration))
    p95 = float(np.percentile(calibration, 95))
    threshold = max(median * OOD_RATIO_MULTIPLIER, p95 * OOD_P95_MULTIPLIER)
    if threshold <= 1e-9:
        threshold = max(1e-6, float(np.max(calibration)) + 0.5)
    return threshold


# =======================================================================================
# Detection: near duplicates
# =======================================================================================


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[max(root_left, root_right)] = min(root_left, root_right)


def _duplicate_findings(
    profiles: list[_ImageProfile],
    threshold: int,
    labels_by_id: dict[str, list[int]] | None = None,
    embeddings: dict[str, np.ndarray] | None = None,
) -> list[Finding]:
    labels_by_id = labels_by_id or {}
    count = len(profiles)
    if count < 2:
        return []

    # Structural distances first (vectorised): a translation/brightness-invariant spectral
    # signature catches augmented copies that pHash drifts away from.
    spectral = np.stack([profile.spectral for profile in profiles]).astype(np.float32)
    structural = np.abs(spectral[:, None, :] - spectral[None, :, :]).mean(axis=2)

    # Cosine similarity on pre-bundled backbone embeddings (FR-2.1), when available.
    cosine: np.ndarray | None = None
    if embeddings and all(profile.sample_id in embeddings for profile in profiles):
        matrix = np.stack([embeddings[profile.sample_id] for profile in profiles]).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-9)
        cosine = matrix @ matrix.T

    union = _UnionFind(count)
    for i in range(count):
        left = profiles[i].phash
        for j in range(i + 1, count):
            structural_match = float(structural[i, j]) <= DUP_STRUCTURAL_THRESHOLD
            cosine_match = cosine is not None and float(cosine[i, j]) >= DUP_COSINE_THRESHOLD
            if hamming(left, profiles[j].phash) <= threshold or structural_match or cosine_match:
                union.union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(count):
        clusters.setdefault(union.find(i), []).append(i)

    findings: list[Finding] = []
    for root in sorted(clusters):
        members = sorted(clusters[root], key=lambda idx: profiles[idx].sample_id)
        if len(members) < 2:
            continue
        hashes = [profiles[idx].phash for idx in members]
        distances = [
            hamming(hashes[a], hashes[b])
            for a in range(len(members))
            for b in range(a + 1, len(members))
        ]
        dhash_distances = [
            hamming(profiles[members[a]].dhash, profiles[members[b]].dhash)
            for a in range(len(members))
            for b in range(a + 1, len(members))
        ]
        structural_distances = [
            float(structural[members[a], members[b]])
            for a in range(len(members))
            for b in range(a + 1, len(members))
        ]
        member_labels = {
            profiles[idx].sample_id: sorted({int(v) for v in labels_by_id.get(profiles[idx].sample_id, [])})
            for idx in members
        }
        distinct_labels = {label for labels in member_labels.values() for label in labels}
        label_conflict = len(distinct_labels) > 1

        size = len(members)
        if size >= 6:
            severity, disposition = Severity.HIGH, Disposition.QUARANTINE
        elif size >= 3:
            severity, disposition = Severity.MEDIUM, Disposition.REVIEW
        else:
            severity, disposition = Severity.LOW, Disposition.REVIEW
        # Identical pixels with contradictory labels is the poisoning pattern, not a benign
        # duplicate: escalate one severity level when the cluster's labels disagree.
        if label_conflict and severity is Severity.LOW:
            severity = Severity.MEDIUM
        elif label_conflict and severity is Severity.MEDIUM:
            severity = Severity.HIGH

        confidence = min(0.98, DUP_PAIR_CONFIDENCE + DUP_CONFIDENCE_STEP * (size - 1))
        if label_conflict:
            confidence = min(0.98, confidence + 0.1)
        representative = profiles[members[0]].sample_id
        findings.append(
            Finding(
                asset_id=representative,
                category="near_duplicate_cluster",
                severity=severity,
                confidence=_clamp01(confidence),
                reason=(
                    f"{size} images collapse to the same perceptual/spectral neighbourhood "
                    f"(pHash Hamming <= {threshold} or structural delta <= "
                    f"{DUP_STRUCTURAL_THRESHOLD}); duplicate flooding biases training."
                    + (
                        " The copies carry conflicting labels, which is a poisoning signal."
                        if label_conflict
                        else ""
                    )
                ),
                evidence={
                    "cluster_size": size,
                    "sample_ids": [profiles[idx].sample_id for idx in members],
                    "member_labels": member_labels,
                    "label_conflict": label_conflict,
                    "representative": representative,
                    "min_hamming": int(min(distances)),
                    "max_hamming": int(max(distances)),
                    "min_dhash_hamming": int(min(dhash_distances)),
                    "max_dhash_hamming": int(max(dhash_distances)),
                    "min_structural_delta": _r(min(structural_distances)),
                    "structural_threshold": DUP_STRUCTURAL_THRESHOLD,
                    "hamming_threshold": int(threshold),
                    **(
                        {
                            "min_cosine": _r(
                                float(
                                    min(
                                        cosine[members[a], members[b]]
                                        for a in range(len(members))
                                        for b in range(a + 1, len(members))
                                    )
                                )
                            ),
                            "cosine_threshold": DUP_COSINE_THRESHOLD,
                            "embedding_backbone": "mobilenet_v3_small_features",
                        }
                        if cosine is not None
                        else {}
                    ),
                },
                recommended_disposition=disposition,
                module=MODULE,
            )
        )
    return findings


# =======================================================================================
# Detection: annotation geometry
# =======================================================================================


def _annotation_findings(
    records: list[SampleRecord],
) -> tuple[list[Finding], list[SampleRecord], dict[int, set[str]]]:
    """Geometry / consistency findings over every sample; also returns blank samples."""
    findings: list[Finding] = []
    blank: list[SampleRecord] = []
    class_members: dict[int, set[str]] = {}

    for record in sorted(records, key=lambda item: item.sample_id):
        for label in record.labels:
            class_members.setdefault(int(label), set()).add(record.sample_id)

        boxes = record.bboxes
        if len(boxes) != len(record.labels):
            findings.append(
                Finding(
                    asset_id=record.sample_id,
                    category="label_count_mismatch",
                    severity=Severity.MEDIUM,
                    confidence=0.9,
                    reason=(
                        f"{len(record.labels)} labels but {len(boxes)} boxes; one array is "
                        "incomplete, which breaks supervised training."
                    ),
                    evidence={"labels": len(record.labels), "boxes": len(boxes)},
                    recommended_disposition=Disposition.REVIEW,
                    module=MODULE,
                )
            )

        if not record.labels and not boxes:
            blank.append(record)
            continue

        for box_index, box in enumerate(boxes):
            values = np.asarray(box, dtype=np.float64)
            if values.size != 4:
                findings.append(
                    Finding(
                        asset_id=record.sample_id,
                        category="label_malformed_box",
                        severity=Severity.HIGH,
                        confidence=0.95,
                        reason=f"box {box_index} does not have four coordinates.",
                        evidence={"box_index": box_index, "box": [float(v) for v in values[:8]]},
                        recommended_disposition=Disposition.REVIEW,
                        module=MODULE,
                    )
                )
                continue
            if not np.all(np.isfinite(values)):
                findings.append(
                    Finding(
                        asset_id=record.sample_id,
                        category="label_malformed_box",
                        severity=Severity.HIGH,
                        confidence=0.98,
                        reason=f"box {box_index} contains non-finite coordinates.",
                        evidence={"box_index": box_index, "box": [float(v) for v in values]},
                        recommended_disposition=Disposition.REVIEW,
                        module=MODULE,
                    )
                )
                continue

            x1, y1, x2, y2 = (float(v) for v in values)
            if x2 <= x1 or y2 <= y1:
                findings.append(
                    Finding(
                        asset_id=record.sample_id,
                        category="label_degenerate_box",
                        severity=Severity.HIGH,
                        confidence=0.98,
                        reason=f"box {box_index} has zero or negative area.",
                        evidence={
                            "box_index": box_index,
                            "box": [_r(x1), _r(y1), _r(x2), _r(y2)],
                        },
                        recommended_disposition=Disposition.REVIEW,
                        module=MODULE,
                    )
                )
                continue

            if any(v < 0.0 or v > 1.0 for v in (x1, y1, x2, y2)):
                findings.append(
                    Finding(
                        asset_id=record.sample_id,
                        category="label_box_out_of_bounds",
                        severity=Severity.MEDIUM,
                        confidence=0.95,
                        reason=(
                            f"box {box_index} lies outside the normalised [0,1] frame; "
                            "coordinates look exported with the wrong scale."
                        ),
                        evidence={
                            "box_index": box_index,
                            "box": [_r(x1), _r(y1), _r(x2), _r(y2)],
                        },
                        recommended_disposition=Disposition.REVIEW,
                        module=MODULE,
                    )
                )

    return findings, blank, class_members


# =======================================================================================
# Detection: adapter-reported data problems
# =======================================================================================


_ADAPTER_ISSUE_RULES: tuple[tuple[str, str, Severity, float, str], ...] = (
    (
        "box outside image bounds",
        "label_box_out_of_bounds",
        Severity.MEDIUM,
        0.95,
        "adapter clamped a box that lay outside the image frame",
    ),
    (
        "zero-area box",
        "label_degenerate_box",
        Severity.HIGH,
        0.95,
        "adapter discarded a zero-area annotation",
    ),
    (
        "malformed bbox",
        "label_malformed_box",
        Severity.HIGH,
        0.90,
        "adapter found an annotation bbox without four coordinates",
    ),
    (
        "expected 5 values",
        "label_malformed_box",
        Severity.MEDIUM,
        0.90,
        "adapter found a label row without the required five values",
    ),
    (
        "non-numeric label row",
        "label_malformed_box",
        Severity.HIGH,
        0.90,
        "adapter found a non-numeric label row",
    ),
    (
        "class id",
        "label_out_of_range_class",
        Severity.MEDIUM,
        0.85,
        "adapter found a class id outside the declared class list",
    ),
    (
        "image file missing",
        "image_missing",
        Severity.HIGH,
        0.90,
        "annotation references an image that is not on disk",
    ),
    (
        "image directory missing",
        "dataset_path_missing",
        Severity.HIGH,
        0.95,
        "the configured image directory does not exist",
    ),
    (
        "duplicate image entry",
        "label_duplicate_entry",
        Severity.LOW,
        0.80,
        "the annotation file lists the same image more than once",
    ),
    (
        "image entry without file_name",
        "label_malformed_manifest",
        Severity.MEDIUM,
        0.90,
        "an annotation image entry has no file name",
    ),
    (
        "image size unknown",
        "label_unverifiable_geometry",
        Severity.MEDIUM,
        0.80,
        "image dimensions were unknown, so box coordinates could not be validated",
    ),
)

_QUARANTINE_CATEGORIES = frozenset({"image_missing", "dataset_path_missing"})


def _issue_asset_id(issue: str) -> str:
    """Best-effort asset id from an adapter issue line (``path: detail``)."""
    if ":" not in issue:
        return "__dataset__"
    prefix = issue.split(":", 1)[0].strip()
    if not prefix or " " in prefix:
        return "__dataset__"
    return prefix


def _adapter_issue_findings(dataset: LoadedDataset) -> tuple[list[Finding], int]:
    """Promote structured-ish adapter warnings (``LoadedDataset.issues``) to findings.

    The COCO/YOLO adapters clamp out-of-range boxes and drop zero-area ones, so the
    original defect no longer exists in ``SampleRecord``. Without this bridge those
    data-quality problems would only live as free-text issue lines.
    """
    issues = [str(issue) for issue in (getattr(dataset, "issues", None) or [])]
    findings: list[Finding] = []
    for issue in sorted(issues):
        for needle, category, severity, confidence, reason in _ADAPTER_ISSUE_RULES:
            if needle not in issue:
                continue
            findings.append(
                Finding(
                    asset_id=_issue_asset_id(issue),
                    category=category,
                    severity=severity,
                    confidence=confidence,
                    reason=reason + ".",
                    evidence={"adapter_issue": issue},
                    recommended_disposition=(
                        Disposition.QUARANTINE
                        if category in _QUARANTINE_CATEGORIES
                        else Disposition.REVIEW
                    ),
                    module=MODULE,
                )
            )
            break
    return findings, len(issues)


# =======================================================================================
# Detection: class imbalance
# =======================================================================================


def _class_counts(records: list[SampleRecord]) -> tuple[dict[int, int], int]:
    counts: dict[int, int] = {}
    for record in records:
        for label in record.labels:
            counts[int(label)] = counts.get(int(label), 0) + 1
    return counts, sum(counts.values())


def _class_imbalance_findings(dataset: LoadedDataset, reference: LoadedDataset) -> list[Finding]:
    counts, total = _class_counts(dataset.samples)
    ref_counts, ref_total = _class_counts(reference.samples)
    if total == 0 or ref_total == 0:
        return []

    findings: list[Finding] = []
    for class_index in sorted(set(counts) | set(ref_counts)):
        current = counts.get(class_index, 0)
        baseline = ref_counts.get(class_index, 0)
        current_share = current / total
        baseline_share = baseline / ref_total
        name = dataset.class_name(class_index)

        if baseline_share >= 0.02 and current_share == 0.0 and baseline >= 5:
            findings.append(
                Finding(
                    asset_id=f"class:{name}",
                    category="label_class_absent",
                    severity=Severity.MEDIUM,
                    confidence=0.7,
                    reason=(
                        f"class {name!r} is absent from the audited split although the clean "
                        f"reference contains {baseline} instances; a whole class was dropped."
                    ),
                    evidence={
                        "class_index": class_index,
                        "class_name": name,
                        "dataset_count": current,
                        "reference_count": baseline,
                        "dataset_share": _r(current_share),
                        "reference_share": _r(baseline_share),
                    },
                    recommended_disposition=Disposition.REVIEW,
                    module=MODULE,
                )
            )
            continue

        if current < 5 or baseline_share <= 0.0:
            continue
        ratio = current_share / baseline_share
        if ratio < CLASS_IMBALANCE_RATIO:
            continue
        severity = Severity.HIGH if ratio >= 6.0 else Severity.MEDIUM
        confidence = _clamp01(0.45 + 0.15 * math.log2(ratio) + 0.1 * min(1.0, current / 20.0))
        findings.append(
            Finding(
                asset_id=f"class:{name}",
                category="label_class_imbalance",
                severity=severity,
                confidence=confidence,
                reason=(
                    f"class {name!r} is {ratio:.1f}x over-represented versus the clean "
                    f"reference split ({current_share:.1%} vs {baseline_share:.1%})."
                ),
                evidence={
                    "class_index": class_index,
                    "class_name": name,
                    "dataset_count": current,
                    "reference_count": baseline,
                    "dataset_share": _r(current_share),
                    "reference_share": _r(baseline_share),
                    "ratio": _r(ratio),
                },
                recommended_disposition=Disposition.REVIEW,
                module=MODULE,
            )
        )
    return findings


# =======================================================================================
# Detection: model-assisted label auditing
# =======================================================================================


def _predict_rows(
    model: ModelWrapper, images: list[np.ndarray], limit: int
) -> tuple[list[np.ndarray], str | None]:
    """Run predict_proba one image at a time; stop cleanly on the first hard failure."""
    rows: list[np.ndarray] = []
    for image in images[:limit]:
        try:
            output = np.asarray(model.predict_proba(np.expand_dims(image, 0)), dtype=np.float64)
        except Exception as exc:  # noqa: BLE001 - degrade, do not crash the scan
            return rows, f"{type(exc).__name__}: {str(exc)[:160]}"
        if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] == 0:
            return rows, f"unexpected predict_proba output shape {tuple(output.shape)}"
        rows.append(output[0])
    return rows, None


def _class_label(names: list[str], index: int) -> str:
    if 0 <= index < len(names):
        return names[index]
    return f"class_{index}"


def _label_audit_findings(
    model: ModelWrapper,
    profiles: list[_ImageProfile],
    cache: dict[str, np.ndarray],
    labels_by_id: dict[str, list[int]],
    class_names: list[str],
) -> tuple[list[Finding], bool, str | None]:
    """Confident-learning style audit: model disagreement + low self-confidence."""
    findings: list[Finding] = []
    candidates = [
        profile
        for profile in sorted(profiles, key=lambda item: item.sample_id)
        if labels_by_id.get(profile.sample_id)
    ]
    if not candidates:
        return findings, False, "no labelled images were profiled"

    step = max(1, len(candidates) // MAX_MODEL_PROBES)
    probes = candidates[::step][:MAX_MODEL_PROBES]
    rows, failure = _predict_rows(
        model, [cache[profile.sample_id] for profile in probes], len(probes)
    )
    if not rows:
        return findings, False, failure or "model returned no probabilities"

    for profile, row in zip(probes, rows):
        given = int(labels_by_id[profile.sample_id][0])
        if given < 0 or given >= row.shape[0]:
            continue
        predicted = int(np.argmax(row))
        p_predicted = float(row[predicted])
        p_given = float(row[given])
        margin = p_predicted - p_given
        if predicted != given and p_predicted >= LABEL_FLIP_PROB and margin >= LABEL_FLIP_MARGIN:
            severity = (
                Severity.HIGH
                if p_predicted >= 0.80 and margin >= LABEL_FLIP_MARGIN + 0.15
                else Severity.MEDIUM
            )
            findings.append(
                Finding(
                    asset_id=profile.sample_id,
                    category="label_flip_suspicion",
                    severity=severity,
                    confidence=_clamp01(0.5 + 0.45 * p_predicted),
                    reason=(
                        f"model predicts {_class_label(class_names, predicted)!r} "
                        f"(p={p_predicted:.2f}) while the label says "
                        f"{_class_label(class_names, given)!r} (p={p_given:.2f})."
                    ),
                    evidence={
                        "given_class": given,
                        "given_name": _class_label(class_names, given),
                        "predicted_class": predicted,
                        "predicted_name": _class_label(class_names, predicted),
                        "p_predicted": _r(p_predicted),
                        "p_given": _r(p_given),
                        "margin": _r(margin),
                        "probe_probabilities": [_r(v) for v in row[: min(10, row.size)]],
                    },
                    recommended_disposition=Disposition.REVIEW,
                    module=MODULE,
                )
            )
        elif p_given < LABEL_LOW_PROB and p_predicted < 0.5:
            findings.append(
                Finding(
                    asset_id=profile.sample_id,
                    category="label_low_confidence",
                    severity=Severity.LOW,
                    confidence=0.45,
                    reason=(
                        f"model has no confident class for this image (p_given={p_given:.2f}, "
                        f"p_max={p_predicted:.2f}); the annotation may be wrong or ambiguous."
                    ),
                    evidence={
                        "given_class": given,
                        "given_name": _class_label(class_names, given),
                        "p_given": _r(p_given),
                        "p_max": _r(p_predicted),
                    },
                    recommended_disposition=Disposition.REVIEW,
                    module=MODULE,
                )
            )
    return findings, True, failure


def _empty_label_findings(
    model: ModelWrapper | None,
    blank_records: list[SampleRecord],
    cache: dict[str, np.ndarray],
    profiles: list[_ImageProfile],
    class_names: list[str],
) -> tuple[list[Finding], bool, str | None]:
    """Empty annotations on content-bearing images (model check, else a weak heuristic)."""
    findings: list[Finding] = []
    blanks = [record for record in sorted(blank_records, key=lambda item: item.sample_id)]
    if not blanks:
        return findings, False, None
    blank_ids = {record.sample_id for record in blanks}

    if model is not None:
        probes = [record for record in blanks if record.sample_id in cache][:MAX_EMPTY_LABEL_PROBES]
        if not probes:
            return findings, False, "no blank-label images were profiled"
        rows, failure = _predict_rows(
            model, [cache[record.sample_id] for record in probes], len(probes)
        )
        for record, row in zip(probes, rows):
            predicted = int(np.argmax(row))
            confidence = float(row[predicted])
            second = float(np.sort(row)[-2]) if row.size >= 2 else 0.0
            if confidence >= EMPTY_LABEL_MODEL_PROB and (confidence - second) >= EMPTY_LABEL_MODEL_MARGIN:
                findings.append(
                    Finding(
                        asset_id=record.sample_id,
                        category="label_empty_annotation",
                        severity=Severity.MEDIUM,
                        confidence=_clamp01(confidence),
                        reason=(
                            f"image has no labels but the model detects "
                            f"{_class_label(class_names, predicted)!r} "
                            f"(p={confidence:.2f}); an annotation is probably missing."
                        ),
                        evidence={
                            "predicted_class": predicted,
                            "predicted_name": _class_label(class_names, predicted),
                            "p_predicted": _r(confidence),
                            "margin": _r(confidence - second),
                            "model_checked": True,
                        },
                        recommended_disposition=Disposition.REVIEW,
                        module=MODULE,
                    )
                )
        return findings, bool(rows), failure

    labelled = [profile for profile in profiles if profile.sample_id not in blank_ids]
    blank_profiles = [profile for profile in profiles if profile.sample_id in blank_ids]
    if len(labelled) < 5 or not blank_profiles:
        return findings, False, None

    edges = np.array([profile.edge_density for profile in labelled], dtype=np.float64)
    threshold = max(float(np.percentile(edges, 90)), float(np.median(edges)) * 1.5, 0.02)
    for profile in sorted(blank_profiles, key=lambda item: item.sample_id):
        if profile.edge_density < threshold:
            continue
        findings.append(
            Finding(
                asset_id=profile.sample_id,
                category="label_empty_annotation",
                severity=Severity.LOW,
                confidence=0.35,
                reason=(
                    "image has no labels while its edge density is above the labelled "
                    "images' 90th percentile; the annotation may be missing (unverified, "
                    "no model available)."
                ),
                evidence={
                    "edge_density": _r(profile.edge_density),
                    "threshold": _r(threshold),
                    "model_checked": False,
                },
                recommended_disposition=Disposition.REVIEW,
                module=MODULE,
            )
        )
    return findings, True, None


# =======================================================================================
# Detection: OOD (embeddings or image statistics)
# =======================================================================================


def _embed_images(
    model: ModelWrapper, ids: list[str], images: list[np.ndarray]
) -> tuple[dict[str, np.ndarray], str | None]:
    if not ids:
        return {}, "no images to embed"
    try:
        activations = np.asarray(model.get_activations(np.stack(images)), dtype=np.float64)
    except Exception as exc:  # noqa: BLE001
        return {}, f"{type(exc).__name__}: {str(exc)[:160]}"
    if activations.ndim != 2 or activations.shape[0] != len(ids):
        return {}, f"unexpected activation shape {tuple(activations.shape)}"
    finite = np.all(np.isfinite(activations), axis=1)
    if not np.any(finite):
        return {}, "activations contained no finite rows"
    return {sid: activations[i] for i, sid in enumerate(ids) if finite[i]}, None


def _embedding_ood_findings(
    model: ModelWrapper,
    dataset: LoadedDataset,
    cache: dict[str, np.ndarray],
    reference: LoadedDataset | None,
    batch_size: int,
    seed: int,
) -> tuple[list[Finding], dict[str, np.ndarray], bool, str | None]:
    ids = _even_subset(list(cache), MAX_EMBED_SAMPLES)
    embeddings, failure = _embed_images(model, ids, [cache[sid] for sid in ids])
    if failure and not embeddings:
        return [], {}, False, failure

    self_reference = reference is None or reference is dataset
    if self_reference:
        reference_embeddings = embeddings
    else:
        _ref_profiles, ref_cache, _, _ = _collect_profiles(
            reference, MAX_REFERENCE_IMAGES, batch_size
        )
        ref_ids = _even_subset(list(ref_cache), MAX_EMBED_SAMPLES)
        reference_embeddings, failure = _embed_images(
            model, ref_ids, [ref_cache[sid] for sid in ref_ids]
        )
        if failure and not reference_embeddings:
            return [], embeddings, False, failure

    if len(reference_embeddings) < OOD_MIN_REFERENCE:
        message = (
            f"only {len(reference_embeddings)} reference embeddings "
            f"(need {OOD_MIN_REFERENCE})"
        )
        return [], embeddings, False, message

    ref_ids_sorted = sorted(reference_embeddings)
    ref_matrix = np.stack([reference_embeddings[sid] for sid in ref_ids_sorted])
    query_ids = sorted(embeddings)
    query_matrix = np.stack([embeddings[sid] for sid in query_ids])

    scaler = StandardScaler().fit(ref_matrix)
    reduced_ref_input = scaler.transform(ref_matrix)
    components = int(
        min(EMBED_PCA_COMPONENTS, reduced_ref_input.shape[1], max(1, len(ref_matrix) - 1))
    )
    if components < 1:
        return [], embeddings, False, "reference embeddings cannot be projected"
    pca = PCA(n_components=components, random_state=seed)
    projected_ref = pca.fit_transform(reduced_ref_input)
    projected_query = pca.transform(scaler.transform(query_matrix))

    calibration = _loo_distances(projected_ref, OOD_K)
    if self_reference:
        query_distances = calibration
    else:
        query_distances = _query_distances(projected_query, projected_ref, OOD_K)
    threshold = _ood_threshold(calibration)

    findings: list[Finding] = []
    for sample_id, distance in zip(query_ids, query_distances):
        if float(distance) <= threshold:
            continue
        ratio = float(distance) / max(threshold, 1e-9)
        findings.append(
            Finding(
                asset_id=sample_id,
                category="ood_embedding",
                severity=Severity.MEDIUM,
                confidence=_clamp01(0.5 + 0.12 * (ratio - 1.0)),
                reason=(
                    "embedding lies far from the clean reference manifold "
                    f"(kNN distance {float(distance):.3f} vs threshold {threshold:.3f})."
                ),
                evidence={
                    "method": "embedding_pca_knn",
                    "distance": _r(float(distance)),
                    "threshold": _r(threshold),
                    "ratio": _r(ratio),
                    "k": OOD_K,
                    "pca_components": components,
                    "reference_size": len(ref_matrix),
                    "self_reference": self_reference,
                },
                recommended_disposition=Disposition.REVIEW,
                module=MODULE,
            )
        )
    return findings, embeddings, True, failure


def _stats_ood_findings(
    profiles: list[_ImageProfile],
    reference: LoadedDataset | None,
    batch_size: int,
    self_reference: bool,
) -> tuple[list[Finding], bool, str | None]:
    dataset_matrix = _image_matrix(profiles)
    if len(dataset_matrix) < OOD_MIN_REFERENCE:
        return [], False, "too few profiled images for kNN OOD"

    if self_reference or reference is None:
        reference_matrix = dataset_matrix
        self_reference = True
    else:
        ref_profiles, _, _, _ = _collect_profiles(reference, MAX_REFERENCE_IMAGES, batch_size)
        if len(ref_profiles) < OOD_MIN_REFERENCE:
            return [], False, "reference split has too few readable images"
        reference_matrix = _image_matrix(ref_profiles)

    scaler = StandardScaler().fit(reference_matrix)
    z_ref = scaler.transform(reference_matrix)
    z_query = scaler.transform(dataset_matrix)

    calibration = _loo_distances(z_ref, OOD_K)
    if self_reference:
        query_distances = calibration
    else:
        query_distances = _query_distances(z_query, z_ref, OOD_K)
    threshold = _ood_threshold(calibration)

    findings: list[Finding] = []
    for profile, distance in zip(profiles, query_distances):
        if float(distance) <= threshold:
            continue
        ratio = float(distance) / max(threshold, 1e-9)
        findings.append(
            Finding(
                asset_id=profile.sample_id,
                category="ood_image_stats",
                severity=Severity.MEDIUM,
                confidence=_clamp01(0.45 + 0.1 * (ratio - 1.0)),
                reason=(
                    "image statistics (brightness/contrast/blur/noise/histogram) lie far "
                    f"from the reference distribution (kNN distance {float(distance):.3f} "
                    f"vs threshold {threshold:.3f})."
                ),
                evidence={
                    "method": "image_stats_knn",
                    "distance": _r(float(distance)),
                    "threshold": _r(threshold),
                    "ratio": _r(ratio),
                    "k": OOD_K,
                    "reference_size": len(reference_matrix),
                    "self_reference": self_reference,
                },
                recommended_disposition=Disposition.REVIEW,
                module=MODULE,
            )
        )
    return findings, True, None


# =======================================================================================
# Detection: trigger injection
# =======================================================================================


def _trigger_findings(profiles: list[_ImageProfile]) -> list[Finding]:
    if not profiles:
        return []
    hf_values = np.array([profile.hf_ratio for profile in profiles], dtype=np.float64)
    corner_values = np.array(
        [profile.corner_hf_ratio for profile in profiles], dtype=np.float64
    )
    patch_values = np.array([profile.patch_hf_spike for profile in profiles], dtype=np.float64)

    hf_threshold = _bimodal_gap_threshold(hf_values)
    if hf_threshold is None:
        hf_threshold = _robust_threshold(hf_values, TRIGGER_HF_FLOOR, 3.0)
    corner_threshold = _robust_threshold(corner_values, TRIGGER_CORNER_FLOOR, 4.0)
    patch_threshold = _robust_threshold(patch_values, TRIGGER_PATCH_FLOOR, 5.0)

    findings: list[Finding] = []
    for profile in profiles:
        hf_ok = profile.hf_ratio > hf_threshold
        corner_ok = profile.corner_hf_ratio > corner_threshold
        patch_ok = profile.patch_hf_spike > patch_threshold
        # Localisation matters: a noisy image raises hf_ratio but not the corner/patch
        # ratios, while a lone natural edge raises one patch but not the spectral share.
        suspicious = hf_ok and (corner_ok or patch_ok)
        if not suspicious:
            continue
        excess = (
            max(0.0, profile.hf_ratio / max(hf_threshold, 1e-9) - 1.0)
            + max(0.0, profile.corner_hf_ratio / max(corner_threshold, 1e-9) - 1.0)
            + max(0.0, profile.patch_hf_spike / max(patch_threshold, 1e-9) - 1.0)
        )
        severity = (
            Severity.HIGH
            if (hf_ok and corner_ok and patch_ok)
            or profile.patch_hf_spike >= 2.0 * patch_threshold
            else Severity.MEDIUM
        )
        findings.append(
            Finding(
                asset_id=profile.sample_id,
                category="trigger_spatial_hf",
                severity=severity,
                confidence=_clamp01(0.45 + 0.15 * min(3.0, excess)),
                reason=(
                    "image carries localised high-frequency energy in a corner/patch, a "
                    "common backdoor-trigger signature."
                ),
                evidence={
                    "hf_ratio": _r(profile.hf_ratio),
                    "hf_threshold": _r(hf_threshold),
                    "fft_anomaly_score": _r(profile.hf_ratio / max(hf_threshold, 1e-9)),
                    "corner_hf_ratio": _r(profile.corner_hf_ratio),
                    "corner_threshold": _r(corner_threshold),
                    "patch_hf_spike": _r(profile.patch_hf_spike),
                    "patch_threshold": _r(patch_threshold),
                    "flags": {
                        "high_frequency": bool(hf_ok),
                        "corner": bool(corner_ok),
                        "patch": bool(patch_ok),
                    },
                },
                recommended_disposition=Disposition.REVIEW,
                module=MODULE,
            )
        )
    return findings


def _reduce_activations(
    matrix: np.ndarray, components: int, seed: int, method: str
) -> np.ndarray:
    """Project standardised activations with PCA or ICA (FR-2.4 allows either)."""
    if method == "ica":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return FastICA(
                n_components=components,
                random_state=seed,
                whiten="unit-variance",
                max_iter=500,
            ).fit_transform(matrix)
    return PCA(n_components=components, random_state=seed).fit_transform(matrix)


def _activation_cluster_findings(
    embeddings: dict[str, np.ndarray],
    labels_by_id: dict[str, list[int]],
    class_names: list[str],
    seed: int,
    projection: str = "auto",
) -> tuple[list[Finding], bool]:
    """PCA/ICA + KMeans per class; a tight minority cluster can be a poisoned sub-population."""
    by_class: dict[int, list[str]] = {}
    for sample_id in sorted(embeddings):
        labels = labels_by_id.get(sample_id) or []
        if labels:
            by_class.setdefault(int(labels[0]), []).append(sample_id)
    if not by_class:
        return [], False

    methods = ("pca", "ica") if projection == "auto" else (projection,)
    findings: list[Finding] = []
    processed = False
    for class_index in sorted(by_class)[:MAX_ACTIVATION_CLASSES]:
        ids = sorted(by_class[class_index])
        if len(ids) < ACTIVATION_MIN_CLASS:
            continue
        matrix = np.stack([embeddings[sample_id] for sample_id in ids])
        scaler = StandardScaler().fit(matrix)
        reduced_input = scaler.transform(matrix)
        components = int(min(6, reduced_input.shape[1], len(ids) - 1))
        if components < 2:
            continue

        best: tuple[float, str, Any, Any, np.ndarray, float, int, int, float] | None = None
        for method in methods:
            try:
                reduced = _reduce_activations(reduced_input, components, seed, method)
            except Exception:  # noqa: BLE001 - ICA may fail to converge on tiny classes
                continue
            kmeans = KMeans(n_clusters=2, n_init=5, random_state=seed).fit(reduced)
            counts = np.bincount(kmeans.labels_, minlength=2)
            if counts.min() < 2:
                continue
            processed = True
            minority_ratio = float(counts.min() / len(ids))
            if not (0.10 <= minority_ratio <= 0.40):
                continue
            centers = kmeans.cluster_centers_
            separation_distance = float(np.linalg.norm(centers[0] - centers[1]))
            within = float(
                np.mean(
                    [
                        np.var(reduced[kmeans.labels_ == cluster], axis=0).sum()
                        for cluster in (0, 1)
                    ]
                )
            )
            separation = separation_distance / (math.sqrt(max(within, 1e-12)) + 1e-6)
            if separation < ACTIVATION_SEPARATION:
                continue
            try:
                silhouette = float(silhouette_score(reduced, kmeans.labels_))
            except Exception:  # noqa: BLE001 - degenerate clusters are not evidence
                continue
            if silhouette < ACTIVATION_SILHOUETTE:
                continue
            minority = int(np.argmin(counts))
            if best is None or separation > best[0]:
                best = (
                    separation,
                    method,
                    kmeans,
                    counts,
                    ids,
                    minority_ratio,
                    minority,
                    components,
                    silhouette,
                )

        if best is None:
            continue
        (
            separation,
            method,
            kmeans,
            counts,
            ids,
            minority_ratio,
            minority,
            components,
            silhouette,
        ) = best
        minority_ids = sorted(
            ids[index] for index in np.where(kmeans.labels_ == minority)[0]
        )
        findings.append(
            Finding(
                asset_id=minority_ids[0],
                category="trigger_activation_cluster",
                severity=Severity.MEDIUM,
                confidence=_clamp01(0.4 + 0.12 * min(4.0, separation)),
                reason=(
                    f"class {_class_label(class_names, class_index)!r} splits into a tight "
                    f"minority activation cluster ({len(minority_ids)}/{len(ids)} images, "
                    f"separation {separation:.2f}); possible trigger sub-population."
                ),
                evidence={
                    "method": f"{method}_kmeans_activations",
                    "projection": method,
                    "class_index": class_index,
                    "class_name": _class_label(class_names, class_index),
                    "sample_ids": minority_ids,
                    "cluster_sizes": [int(v) for v in counts],
                    "minority_ratio": _r(minority_ratio),
                    "separation": _r(separation),
                    "cluster_silhouette": _r(silhouette),
                    "components": components,
                },
                recommended_disposition=Disposition.REVIEW,
                module=MODULE,
            )
        )
    return findings, processed


def _detect_spectral_signatures(
    embeddings: np.ndarray,
    labels: list[int],
    sample_ids: list[str],
    mad_threshold: float = SPECTRAL_MAD_THRESHOLD,
) -> list[Finding]:
    """Spectral Signatures: per-class SVD outlier detection over penultimate embeddings.

    For each class the embedding matrix is centred and decomposed.  A poisoned
    sub-population that shares a trigger feature collapses onto one dominant direction, so
    its members have an extreme squared projection onto the top right singular vector.
    A sample must clear two gates to be flagged: the ``median + mad_threshold * MAD``
    statistical screen, and the ``SPECTRAL_STRONG_Z`` effect-size guard.  With only a few
    samples per class the MAD is unstable, so the guard is what separates a real injected
    direction from ordinary heavy-tailed class spread.  The variance guard additionally
    keeps a near-constant clean class from amplifying floating-point noise into fake
    outliers.
    """
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        return []
    if matrix.shape[0] != len(sample_ids) or matrix.shape[0] != len(labels):
        return []

    label_array = np.asarray(labels)
    findings: list[Finding] = []
    for class_id in sorted({int(value) for value in label_array.tolist()}):
        if class_id < 0:
            continue
        indices = np.where(label_array == class_id)[0]
        if len(indices) < SPECTRAL_MIN_CLASS:
            continue

        block = matrix[indices]
        centred = block - block.mean(axis=0, keepdims=True)
        variance = float(np.mean(np.var(centred, axis=0)))
        if not np.isfinite(variance) or variance < SPECTRAL_MIN_VARIANCE:
            continue

        try:
            _u, singular, vt = np.linalg.svd(centred, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        if (
            singular.size == 0
            or float(singular[0]) < SPECTRAL_MIN_TOP_SINGULAR
            or vt.size == 0
        ):
            continue

        projection = centred @ vt[0]
        scores = projection ** 2
        median = float(np.median(scores))
        mad = float(np.median(np.abs(scores - median)))
        if mad <= 0.0 or not np.isfinite(mad):
            continue
        threshold = median + float(mad_threshold) * mad
        scale = 1.4826 * mad  # MAD -> robust standard deviation for the reported z

        for local_index, score in enumerate(scores):
            if float(score) <= threshold:
                continue
            mad_z = (float(score) - median) / max(scale, 1e-12)
            if mad_z < SPECTRAL_STRONG_Z:
                # A statistical outlier, but not an extreme one: ordinary class spread on a
                # small class.  Do not quarantine clean data on this alone.
                continue
            sample_index = int(indices[local_index])
            findings.append(
                Finding(
                    asset_id=sample_ids[sample_index],
                    category="trigger_spectral_signature",
                    severity=Severity.HIGH,
                    confidence=_clamp01(0.70 + 0.025 * min(10.0, mad_z)),
                    reason=(
                        "embedding is an extreme outlier along the class's dominant spectral "
                        "direction, the signature of a shared trigger feature."
                    ),
                    evidence={
                        "spectral_score": _r(float(score)),
                        "mad_z": _r(mad_z),
                        "class_id": class_id,
                        "threshold": _r(threshold),
                        "median": _r(median),
                        "mad": _r(mad),
                        "class_size": int(len(indices)),
                        "singular_value": _r(float(singular[0])),
                    },
                    recommended_disposition=Disposition.QUARANTINE,
                    module=MODULE,
                )
            )
    return findings


# =======================================================================================
# Source-level risk aggregation
# =======================================================================================


def _source_risk_assessments(
    dataset: LoadedDataset, findings: list[Finding]
) -> list[SourceRiskAssessment]:
    groups = dataset.source_index()
    if not groups:
        return []

    sample_ids = {record.sample_id for record in dataset.samples}
    class_members: dict[int, set[str]] = {}
    for record in dataset.samples:
        for label in record.labels:
            class_members.setdefault(int(label), set()).add(record.sample_id)

    affected: list[tuple[set[str], Finding]] = []
    for finding in findings:
        ids: set[str] = set()
        raw = finding.evidence.get("sample_ids")
        if isinstance(raw, list):
            ids.update(str(value) for value in raw if str(value) in sample_ids)
        if finding.asset_id in sample_ids:
            ids.add(finding.asset_id)
        class_index = finding.evidence.get("class_index")
        if isinstance(class_index, int) and class_index in class_members:
            ids.update(class_members[class_index])
        if ids:
            affected.append((ids, finding))

    assessments: list[SourceRiskAssessment] = []
    for (kind, value), records in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        group_ids = {record.sample_id for record in records}
        if not group_ids:
            continue
        relevant = [(ids, finding) for ids, finding in affected if ids & group_ids]
        flagged: set[str] = set()
        for ids, _ in relevant:
            flagged |= ids & group_ids

        severity_counts: dict[str, int] = {}
        categories: dict[str, set[Severity]] = {}
        for _, finding in relevant:
            severity_counts[finding.severity.value] = (
                severity_counts.get(finding.severity.value, 0) + 1
            )
            categories.setdefault(finding.category, set()).add(finding.severity)

        worst_per_category = [
            max(severities, key=lambda item: _SEV_RANK[item])
            for severities in categories.values()
        ]
        severity_component = min(
            25.0, 3.5 * sum(_SEV_RANK[severity] for severity in worst_per_category)
        )
        flag_ratio = len(flagged) / len(group_ids)
        systematic = flag_ratio >= 0.5 and len(flagged) >= 2
        bonus = 15.0 if systematic else 0.0

        counts = Counter(finding.category for _, finding in relevant)
        top_categories = [
            category
            for category, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:3]
        ]
        if (
            top_categories
            and len(relevant) >= 3
            and counts[top_categories[0]] >= 0.6 * len(relevant)
        ):
            bonus += 10.0
            systematic = True

        risk_score = _clamp(60.0 * flag_ratio + severity_component + bonus, 0.0, 100.0)
        worst_rank = max(
            (_SEV_RANK[finding.severity] for _, finding in relevant), default=0
        )
        if risk_score >= 70.0 or (
            worst_rank >= _SEV_RANK[Severity.HIGH] and flag_ratio >= 0.2
        ):
            disposition = Disposition.QUARANTINE
        elif risk_score >= 35.0 or relevant:
            disposition = Disposition.REVIEW
        else:
            disposition = Disposition.ACCEPT
        assessments.append(
            SourceRiskAssessment(
                source_key=f"{kind}:{value}",
                source_type=kind,
                sample_count=len(group_ids),
                flagged_count=len(flagged),
                flag_ratio=_r(flag_ratio),
                risk_score=_r(risk_score, 2),
                severity_counts=dict(sorted(severity_counts.items())),
                systematic=systematic,
                top_categories=top_categories,
                recommended_disposition=disposition,
            )
        )

    assessments.sort(key=lambda item: (-item.risk_score, item.source_key))
    return assessments[:256]


# =======================================================================================
# Finalisation
# =======================================================================================


def _attach_provenance(findings: list[Finding], records: list[SampleRecord]) -> None:
    """Annotate each finding with the provenance of its asset (FR-2.5 / dashboard filter)."""
    by_id = {record.sample_id: record for record in records}
    for finding in findings:
        record = by_id.get(finding.asset_id)
        if record is None:
            continue
        if record.contributor_id:
            finding.evidence.setdefault("contributor_id", record.contributor_id)
        if record.batch_id:
            finding.evidence.setdefault("batch_id", record.batch_id)
        if record.source_id:
            finding.evidence.setdefault("source_id", record.source_id)
        for kind, value in (
            ("contributor", record.contributor_id),
            ("batch", record.batch_id),
            ("source", record.source_id),
        ):
            if value:
                finding.evidence.setdefault("source_key", f"{kind}:{value}")
                break


def _finalize_findings(findings: list[Finding], summary: ModuleSummary) -> list[Finding]:
    by_category: dict[str, list[Finding]] = {}
    for finding in findings:
        by_category.setdefault(finding.category, []).append(finding)

    kept: list[Finding] = []
    for category in sorted(by_category):
        items = sorted(
            by_category[category],
            key=lambda finding: (-_SEV_RANK[finding.severity], finding.asset_id),
        )
        if len(items) > MAX_FINDINGS_PER_CATEGORY:
            dropped = len(items) - MAX_FINDINGS_PER_CATEGORY
            summary.notes.append(
                f"{dropped} '{category}' findings truncated at "
                f"{MAX_FINDINGS_PER_CATEGORY} for output safety."
            )
            items = items[:MAX_FINDINGS_PER_CATEGORY]
        kept.extend(items)
    kept.sort(key=lambda finding: (finding.category, -_SEV_RANK[finding.severity], finding.asset_id))
    return kept


def _summary_confidence(
    checks: set[str], separate_reference: bool, truncated: bool
) -> float:
    confidence = 0.60
    if "ood_embedding_knn" in checks:
        confidence += 0.20
    if "label_confident_learning" in checks:
        confidence += 0.10
    if separate_reference:
        confidence += 0.05
    if truncated:
        confidence -= 0.05
    return _clamp01(confidence)


# =======================================================================================
# Public API
# =======================================================================================


def scan_training_data(
    dataset: LoadedDataset,
    model: ModelWrapper | None = None,
    reference: LoadedDataset | None = None,
    *,
    settings: Settings | None = None,
    seed: int = 0,
) -> tuple[list[Finding], list[SourceRiskAssessment], ModuleSummary]:
    """Audit a training split for poisoning and label-integrity problems.

    Parameters
    ----------
    dataset:
        Split to audit. Missing/unreadable images become findings.
    model:
        Optional local model. ``None`` and ``black_box`` are both supported; model-only
        checks are reported in ``ModuleSummary.checks_unavailable``.
    reference:
        Optional clean reference split. When ``None`` (or the same object as ``dataset``)
        the dataset is its own reference and that limitation is recorded.
    settings, seed:
        Deterministic configuration. The RNG is seeded before any work.
    """
    seed_everything(seed)
    settings = settings or get_settings()
    batch_size = max(1, min(16, int(getattr(settings, "batch_size", 8) or 8)))

    summary = ModuleSummary(module=MODULE)
    access = _access_level(model)
    summary.access_mode = access

    records = list(getattr(dataset, "samples", []) or [])
    if not records:
        summary.status = "unavailable"
        summary.notes.append("Dataset is empty; no integrity checks executed.")
        summary.limitations.append("No samples were available for analysis.")
        return [], [], summary

    profiles, cache, truncated, errors = _collect_profiles(
        dataset, MAX_SCAN_IMAGES, batch_size, settings
    )
    findings: list[Finding] = []
    checks: set[str] = set()

    for error in errors:
        findings.append(
            Finding(
                asset_id=error["sample_id"],
                category="image_unreadable",
                severity=Severity.MEDIUM,
                confidence=0.95,
                reason="image could not be decoded; the sample cannot be trained on as-is.",
                evidence=dict(error),
                recommended_disposition=Disposition.QUARANTINE,
                module=MODULE,
            )
        )

    if not profiles:
        summary.status = "unavailable"
        summary.notes.append("No image in the dataset could be decoded.")
        summary.limitations.append("Every profiling attempt failed; no checks were possible.")
        return _finalize_findings(findings, summary), [], summary

    summary.notes.append(
        f"Profiled {len(profiles)} of {len(records)} samples at {ANALYSIS_SIZE}px "
        f"(cap {MAX_SCAN_IMAGES})."
    )
    if truncated:
        summary.limitations.append(
            "Large dataset: checks ran on a deterministic stride sample, not every image."
        )

    separate_reference = (
        reference is not None
        and reference is not dataset
        and len(getattr(reference, "samples", []) or []) > 0
    )
    if not separate_reference:
        summary.limitations.append(
            "No separate clean reference split supplied: the dataset is its own reference, "
            "so OOD/outlier checks are intra-dataset and class-imbalance checks are skipped."
        )

    labels_by_id = {record.sample_id: list(record.labels) for record in records}

    # 1. Near duplicates.
    duplicate_threshold = int(getattr(settings, "duplicate_hamming", 6))
    duplicate_embeddings: dict[str, np.ndarray] | None = None
    if len(profiles) >= 2:
        from ..core.models import get_reference_backbone

        backbone = get_reference_backbone()
        if backbone is not None:
            try:
                features = backbone.embed(
                    np.stack([cache[profile.sample_id] for profile in profiles])
                )
                duplicate_embeddings = {
                    profile.sample_id: features[index]
                    for index, profile in enumerate(profiles)
                }
            except Exception as exc:  # noqa: BLE001 - embeddings are an enhancement
                summary.notes.append(f"Embedding-assisted duplicate check degraded: {exc!r}")
    findings.extend(
        _duplicate_findings(profiles, duplicate_threshold, labels_by_id, duplicate_embeddings)
    )
    checks.add("perceptual_duplicate_clustering")
    if duplicate_embeddings is not None:
        checks.add("embedding_cosine_duplicates")

    # 2. Annotation geometry / consistency.
    annotation_findings, blank_records, _class_members = _annotation_findings(records)
    findings.extend(annotation_findings)
    checks.add("label_box_geometry")

    adapter_findings, adapter_issue_count = _adapter_issue_findings(dataset)
    if adapter_findings:
        findings.extend(adapter_findings)
        checks.add("adapter_reported_issues")
        summary.notes.append(
            f"Promoted {len(adapter_findings)} of {adapter_issue_count} adapter-reported "
            "data-quality issues to findings; the remainder are informational."
        )

    # 3. Class imbalance against a separate reference.
    if separate_reference:
        findings.extend(_class_imbalance_findings(dataset, reference))
        checks.add("label_class_imbalance")
    else:
        summary.checks_unavailable.append(
            "label_class_imbalance (requires a separate reference split)"
        )

    # 4. Empty labels on content-bearing images.
    empty_findings, empty_checked, empty_failure = _empty_label_findings(
        model, blank_records, cache, profiles, list(dataset.class_names)
    )
    findings.extend(empty_findings)
    if empty_checked:
        checks.add("label_empty_annotation")
    if empty_failure:
        summary.notes.append(f"Empty-label check degraded: {empty_failure}")

    # 5. Confident-learning label audit.
    if model is not None:
        audit_findings, audit_used, audit_failure = _label_audit_findings(
            model, profiles, cache, labels_by_id, list(dataset.class_names)
        )
        findings.extend(audit_findings)
        if audit_used:
            checks.add("label_confident_learning")
        else:
            summary.checks_unavailable.append(
                "label_confident_learning (model probing failed)"
            )
        if audit_failure:
            summary.notes.append(f"Label audit degraded: {audit_failure}")
    else:
        summary.checks_unavailable.append(
            "label_confident_learning (requires a model)"
        )

    # 6. OOD: embedding kNN when white-box, image statistics otherwise.
    embeddings: dict[str, np.ndarray] = {}
    embedding_used = False
    if model is not None and access == AccessLevel.WHITE_BOX:
        ood_findings, embeddings, embedding_used, ood_failure = _embedding_ood_findings(
            model, dataset, cache, reference, batch_size, seed
        )
        findings.extend(ood_findings)
        if embedding_used:
            checks.add("ood_embedding_knn")
        else:
            summary.checks_unavailable.append(
                "ood_embedding_knn (white-box embeddings unavailable)"
            )
            if ood_failure:
                summary.notes.append(f"Embedding OOD degraded: {ood_failure}")
    elif model is None:
        summary.checks_unavailable.append(
            "ood_embedding_knn (requires a white-box model)"
        )
    else:
        summary.checks_unavailable.append(
            "ood_embedding_knn (requires white-box access; model is black_box)"
        )

    if not embedding_used:
        stats_findings, stats_used, stats_failure = _stats_ood_findings(
            profiles, reference, batch_size, self_reference=not separate_reference
        )
        findings.extend(stats_findings)
        if stats_used:
            checks.add("ood_image_stats_knn")
        elif stats_failure:
            summary.notes.append(f"Statistic OOD skipped: {stats_failure}")

    # 7. Trigger injection: spatial always, activation clustering when embeddings exist.
    findings.extend(_trigger_findings(profiles))
    checks.add("trigger_spatial_hf")

    if embeddings:
        cluster_findings, cluster_used = _activation_cluster_findings(
            embeddings,
            labels_by_id,
            list(dataset.class_names),
            seed,
            projection=getattr(settings, "activation_projection", "auto"),
        )
        findings.extend(cluster_findings)
        if cluster_used:
            checks.add("trigger_activation_clustering")
        else:
            summary.checks_unavailable.append(
                "trigger_activation_clustering (no class had enough embedded samples)"
            )
    else:
        if model is None:
            reason = "no model"
        elif access == AccessLevel.BLACK_BOX:
            reason = "black_box model"
        else:
            reason = "white-box embeddings unavailable"
        summary.checks_unavailable.append(
            f"trigger_activation_clustering (requires a white-box model; {reason})"
        )

    # 7b. Spectral Signatures: SVD outlier detection over the same white-box embeddings.
    if embeddings:
        spectral_ids = sorted(embeddings)
        spectral_matrix = np.stack([embeddings[sample_id] for sample_id in spectral_ids])
        spectral_labels: list[int] = []
        for sample_id in spectral_ids:
            sample_labels = labels_by_id.get(sample_id) or []
            spectral_labels.append(int(sample_labels[0]) if sample_labels else -1)
        findings.extend(
            _detect_spectral_signatures(
                spectral_matrix,
                spectral_labels,
                spectral_ids,
                SPECTRAL_MAD_THRESHOLD,
            )
        )
        checks.add("trigger_spectral_signature")
    else:
        if model is None:
            spectral_reason = "no model"
        elif access == AccessLevel.BLACK_BOX:
            spectral_reason = "black_box model"
        else:
            spectral_reason = "white-box embeddings unavailable"
        summary.checks_unavailable.append(
            f"trigger_spectral_signature (requires a white-box model; {spectral_reason})"
        )

    # 8. Source-level aggregation.
    _attach_provenance(findings, records)
    source_risks = _source_risk_assessments(dataset, findings)
    if source_risks:
        checks.add("source_risk_aggregation")
    elif not any(getattr(record, "has_provenance", False) for record in records):
        summary.notes.append(
            "No contributor/batch/source metadata: source-level risk aggregation skipped; "
            "findings are reported per sample only."
        )
    else:
        summary.notes.append(
            "Provenance exists but no finding could be attributed to a source group."
        )

    findings = _finalize_findings(findings, summary)

    summary.checks_executed = sorted(checks)
    summary.checks_unavailable = sorted(set(summary.checks_unavailable))
    if model is None:
        summary.notes.append(
            "No model supplied: activation-based checks were replaced by image-statistic "
            "heuristics and label auditing was skipped."
        )
    elif access == AccessLevel.BLACK_BOX:
        summary.notes.append(
            "Black-box model: activation clustering and embedding OOD were skipped; "
            "prediction-based label auditing and image-statistic OOD were used instead."
        )
    if model is not None:
        summary.limitations.append(
            "Model-assisted label checks assume single-label classification and use each "
            "sample's first label; multi-label samples are only checked for box geometry."
        )
        summary.limitations.append(
            "Model output columns are assumed to align with dataset label ids/class names."
        )
    summary.notes.append(
        f"{len(findings)} findings over {len(profiles)} profiled images."
    )

    summary.confidence = _summary_confidence(checks, separate_reference, truncated)
    if summary.checks_unavailable or truncated or errors:
        summary.status = "partial"
    else:
        summary.status = "ok"
    return findings, source_risks, summary


__all__ = ["scan_training_data"]
