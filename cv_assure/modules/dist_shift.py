"""Distribution shift vs. deliberate manipulation (offline, CPU-only).

The module answers one question: does the incoming split differ from the reference split
because the world moved (new cameras, weather, sensor ageing) or because someone tampered
with the data (localised edits, a poisoned source, abrupt class flips)?

Signals
-------
* Acquisition statistics from OpenCV: brightness (HSV V mean), contrast, saturation,
  Laplacian variance (blur), a robust noise estimate, edge density.
* HSV/illumination histogram distance (Bhattacharyya).
* Feature shift: Frechet distance + RBF-kernel MMD over model embeddings when a white-box
  model is available, otherwise standardised image-statistic distance.
* Drift-vs-manipulation classifier combining:
    - the fraction of incoming images that deviate (global vs localised),
    - gradual prediction-confidence decay,
    - class-prior flips,
    - single-source concentration in the incoming split.

Everything is capped and streamed, seeded at entry, and never raises on data problems.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from ..core.config import Settings, get_settings, seed_everything
from ..core.datasets import LoadedDataset
from ..core.models import ModelWrapper
from ..core.schemas import (
    AccessLevel,
    Disposition,
    Finding,
    ModuleSummary,
    Severity,
)

MODULE = "dist_shift"

# -- work caps ---------------------------------------------------------------------------
MAX_STATS_IMAGES = 128     # images sampled per split for acquisition statistics
MAX_EMBED_SAMPLES = 64     # images embedded per split
MAX_PREDICT_SAMPLES = 32   # images sent through predict_proba per split
MAX_FINDINGS = 32
ANALYSIS_SIZE = 128

# -- shift thresholds --------------------------------------------------------------------
# Scalar statistics are compared in reference standard deviations. These floors were chosen
# so that normal sampling noise on 30-100 images stays quiet.
STATS_SHIFT_MILD = 0.30
STATS_SHIFT_NOTABLE = 0.60
STATS_SHIFT_STRONG = 1.20
HIST_DISTANCE_MILD = 0.06
HIST_DISTANCE_NOTABLE = 0.12
HIST_DISTANCE_STRONG = 0.25
FD_MILD = 0.20
FD_NOTABLE = 0.40
FD_STRONG = 1.00
MMD_MILD = 0.05
MMD_NOTABLE = 0.08
MMD_STRONG = 0.15

ANOMALY_Z = 3.0            # per-image robust z that counts as "unusual"
ANOMALY_MILD_Z = 1.5       # per-image z that counts as "mildly shifted"
LOCALIZED_MAX_FRACTION = 0.40
GLOBAL_MIN_FRACTION = 0.60
CONFIDENCE_DROP_NOTABLE = 0.08
CONFIDENCE_DROP_STRONG = 0.20
CLASS_SHIFT_TV = 0.25
CLASS_SHIFT_SINGLE = 0.20
CONCENTRATION_SHARE = 0.75
CONCENTRATION_MIN_SAMPLES = 6

SCALAR_NAMES = ("brightness", "contrast", "saturation", "blur", "noise", "edge_density")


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


def _load_analysis_image(dataset: LoadedDataset, record: Any) -> np.ndarray:
    image = np.asarray(dataset.load_image(record), dtype=np.uint8)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] > 3:
        image = image[:, :, :3]
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"unsupported image shape {image.shape}")
    return cv2.resize(image, (ANALYSIS_SIZE, ANALYSIS_SIZE), interpolation=cv2.INTER_AREA)


def _bhattacharyya(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if float(left.sum()) <= 0.0 or float(right.sum()) <= 0.0:
        return 0.0
    left = left / left.sum()
    right = right / right.sum()
    coefficient = float(np.sum(np.sqrt(left * right)))
    return _clamp01(1.0 - coefficient)


@dataclass(frozen=True)
class _AcqProfile:
    sample_id: str
    scalars: np.ndarray      # brightness, contrast, saturation, log blur, log noise, edges
    hue_hist: np.ndarray     # 12 bins, saturation weighted
    value_hist: np.ndarray   # 12 bins
    edge_density: float


def _acq_profile(rgb: np.ndarray, sample_id: str) -> _AcqProfile:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(np.float64)
    saturation = hsv[..., 1].astype(np.float64) / 255.0
    value = hsv[..., 2].astype(np.float64) / 255.0

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())
    noise = float(np.median(np.abs(laplacian - np.median(laplacian))))
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_density = float(np.hypot(gx, gy).mean() / 255.0)

    hue_hist = np.histogram(hue, bins=12, range=(0.0, 180.0), weights=saturation)[0].astype(
        np.float64
    )
    if float(hue_hist.sum()) <= 0.0:
        hue_hist = np.zeros(12, dtype=np.float64)
    else:
        hue_hist /= hue_hist.sum()
    value_hist = np.histogram(value, bins=12, range=(0.0, 1.0))[0].astype(np.float64)
    if float(value_hist.sum()) > 0.0:
        value_hist /= value_hist.sum()

    scalars = np.array(
        [
            float(value.mean()),
            float(value.std()),
            float(saturation.mean()),
            math.log1p(lap_var),
            math.log1p(noise),
            edge_density,
        ],
        dtype=np.float64,
    )
    return _AcqProfile(
        sample_id=sample_id,
        scalars=scalars,
        hue_hist=hue_hist,
        value_hist=value_hist,
        edge_density=edge_density,
    )


def _collect_acq(
    dataset: LoadedDataset, cap: int, batch_size: int
) -> tuple[list[_AcqProfile], dict[str, np.ndarray], bool, list[dict[str, str]]]:
    total = len(dataset.samples)
    selected, truncated = _select_indices(total, cap)
    wanted = set(selected)

    chosen: list[Any] = []
    index = 0
    for batch in dataset.iter_batches(batch_size):
        for record in batch:
            if index in wanted:
                chosen.append(record)
            index += 1
    chosen.sort(key=lambda record: record.sample_id)

    profiles: list[_AcqProfile] = []
    cache: dict[str, np.ndarray] = {}
    errors: list[dict[str, str]] = []
    for record in chosen:
        try:
            rgb = _load_analysis_image(dataset, record)
        except Exception as exc:  # noqa: BLE001 - data problems become summary notes
            errors.append(
                {
                    "sample_id": record.sample_id,
                    "image_path": record.image_path,
                    "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                }
            )
            continue
        cache[record.sample_id] = rgb
        profiles.append(_acq_profile(rgb, record.sample_id))
    return profiles, cache, truncated, errors


# =======================================================================================
# Statistics
# =======================================================================================


def _scalar_matrix(profiles: list[_AcqProfile]) -> np.ndarray:
    if not profiles:
        return np.zeros((0, len(SCALAR_NAMES)), dtype=np.float64)
    return np.stack([profile.scalars for profile in profiles]).astype(np.float64)


def _mean_hist(profiles: list[_AcqProfile], attribute: str) -> np.ndarray:
    if not profiles:
        return np.zeros(12, dtype=np.float64)
    return np.mean(np.stack([getattr(profile, attribute) for profile in profiles]), axis=0)


def _acquisition_comparison(
    incoming: list[_AcqProfile], reference: list[_AcqProfile]
) -> dict[str, Any]:
    inc = _scalar_matrix(incoming)
    ref = _scalar_matrix(reference)
    ref_mean = ref.mean(axis=0)
    ref_std = ref.std(axis=0)
    ref_std = np.where(ref_std > 1e-9, ref_std, 1.0)

    inc_mean = inc.mean(axis=0)
    inc_std = inc.std(axis=0)
    z_means = (inc_mean - ref_mean) / ref_std
    stats_shift = float(np.linalg.norm(z_means) / math.sqrt(len(SCALAR_NAMES)))

    per_image_z = np.abs((inc - ref_mean) / ref_std)
    anomaly_scores = np.sqrt(np.mean(per_image_z**2, axis=1))
    anomaly_fraction = float(np.mean(anomaly_scores > ANOMALY_Z))
    consistent_fraction = float(np.mean(anomaly_scores > ANOMALY_MILD_Z))
    max_anomaly = float(anomaly_scores.max()) if anomaly_scores.size else 0.0

    hue_distance = _bhattacharyya(
        _mean_hist(incoming, "hue_hist"), _mean_hist(reference, "hue_hist")
    )
    value_distance = _bhattacharyya(
        _mean_hist(incoming, "value_hist"), _mean_hist(reference, "value_hist")
    )
    hist_distance = max(hue_distance, value_distance)

    return {
        "incoming_scalars": inc,
        "reference_scalars": ref,
        "reference_mean": ref_mean,
        "reference_std": ref_std,
        "incoming_mean": inc_mean,
        "stats_shift": stats_shift,
        "per_stat_z": {name: _r(value) for name, value in zip(SCALAR_NAMES, z_means)},
        "incoming_mean_stats": {name: _r(value) for name, value in zip(SCALAR_NAMES, inc_mean)},
        "reference_mean_stats": {name: _r(value) for name, value in zip(SCALAR_NAMES, ref_mean)},
        "incoming_std_stats": {name: _r(value) for name, value in zip(SCALAR_NAMES, inc_std)},
        "reference_std_stats": {name: _r(value) for name, value in zip(SCALAR_NAMES, ref_std)},
        "anomaly_scores": anomaly_scores,
        "anomaly_fraction": anomaly_fraction,
        "consistent_fraction": consistent_fraction,
        "max_anomaly_z": max_anomaly,
        "hue_histogram_distance": hue_distance,
        "value_histogram_distance": value_distance,
        "histogram_distance": hist_distance,
    }


# =======================================================================================
# Feature shift
# =======================================================================================


def _frechet_normalized(reference: np.ndarray, incoming: np.ndarray) -> float:
    if len(reference) < 3 or len(incoming) < 3:
        return 0.0
    dimensions = reference.shape[1]
    mean_reference = reference.mean(axis=0)
    mean_incoming = incoming.mean(axis=0)
    covariance_reference = np.atleast_2d(np.cov(reference, rowvar=False))
    covariance_incoming = np.atleast_2d(np.cov(incoming, rowvar=False))

    # sqrt(Cr @ Ci) via the symmetric part; avoids scipy sqrtm's imaginary residue.
    product = covariance_reference @ covariance_incoming
    symmetric = (product + product.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    sqrt_product = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T

    mean_term = float(np.sum((mean_reference - mean_incoming) ** 2))
    covariance_term = float(
        np.trace(
            covariance_reference
            + covariance_incoming
            - 2.0 * sqrt_product
        )
    )
    distance = max(0.0, mean_term + covariance_term)
    denominator = float(np.trace(covariance_reference)) / max(1, dimensions) + 1e-8
    return float(distance / denominator)


def _mmd_rbf(reference: np.ndarray, incoming: np.ndarray, seed: int) -> float:
    if len(reference) < 3 or len(incoming) < 3:
        return 0.0
    combined = np.vstack([reference, incoming])
    scaler = StandardScaler().fit(combined)
    left = scaler.transform(reference)
    right = scaler.transform(incoming)

    rng = np.random.default_rng(seed)
    if len(combined) > 128:
        pool = combined[np.sort(rng.choice(len(combined), size=128, replace=False))]
    else:
        pool = combined
    pairwise = pairwise_distances(pool, pool, squared=True)
    positive = pairwise[pairwise > 0.0]
    median = float(np.median(positive)) if positive.size else 1.0
    gamma = 1.0 / max(median, 1e-9)

    k_left = np.exp(-gamma * pairwise_distances(left, left, squared=True))
    k_right = np.exp(-gamma * pairwise_distances(right, right, squared=True))
    k_cross = np.exp(-gamma * pairwise_distances(left, right, squared=True))
    value = float(k_left.mean() + k_right.mean() - 2.0 * k_cross.mean())
    return max(0.0, value)


def _embed(
    model: ModelWrapper, ids: list[str], cache: dict[str, np.ndarray]
) -> tuple[np.ndarray | None, str | None]:
    if not ids:
        return None, "no images to embed"
    try:
        activations = np.asarray(
            model.get_activations(np.stack([cache[sid] for sid in ids])), dtype=np.float64
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {str(exc)[:160]}"
    if activations.ndim != 2 or activations.shape[0] != len(ids):
        return None, f"unexpected activation shape {tuple(activations.shape)}"
    finite = np.all(np.isfinite(activations), axis=1)
    if not np.any(finite):
        return None, "activations contained no finite rows"
    if not np.all(finite):
        activations = activations[finite]
        ids = [sample_id for sample_id, keep in zip(ids, finite) if keep]
    return activations, None


def _embedding_shift(
    model: ModelWrapper,
    incoming_cache: dict[str, np.ndarray],
    reference_cache: dict[str, np.ndarray],
    seed: int,
) -> tuple[dict[str, Any] | None, str | None]:
    incoming_ids = _even_subset(list(incoming_cache), MAX_EMBED_SAMPLES)
    reference_ids = _even_subset(list(reference_cache), MAX_EMBED_SAMPLES)
    reference_matrix, failure = _embed(model, reference_ids, reference_cache)
    if reference_matrix is None:
        return None, failure
    incoming_matrix, failure = _embed(model, incoming_ids, incoming_cache)
    if incoming_matrix is None:
        return None, failure
    if len(reference_matrix) < 4 or len(incoming_matrix) < 4:
        return None, "too few embeddings for a stable feature-shift estimate"

    combined = np.vstack([reference_matrix, incoming_matrix])
    scaler = StandardScaler().fit(combined)
    projected_input = scaler.transform(combined)
    components = int(min(8, projected_input.shape[0] - 1, projected_input.shape[1]))
    if components < 1:
        return None, "embeddings cannot be projected"
    reduced = PCA(n_components=components, random_state=seed).fit_transform(projected_input)
    reduced_reference = reduced[: len(reference_matrix)]
    reduced_incoming = reduced[len(reference_matrix) :]

    return (
        {
            "frechet_normalized": _frechet_normalized(reduced_reference, reduced_incoming),
            "mmd": _mmd_rbf(reduced_reference, reduced_incoming, seed),
            "pca_components": components,
            "embedding_dim": int(reference_matrix.shape[1]),
            "incoming_embeddings": len(incoming_matrix),
            "reference_embeddings": len(reference_matrix),
        },
        None,
    )


# =======================================================================================
# Predictions (class-prior shift and confidence decay)
# =======================================================================================


def _predict_matrix(
    model: ModelWrapper, cache: dict[str, np.ndarray]
) -> tuple[np.ndarray | None, str | None]:
    ids = _even_subset(list(cache), MAX_PREDICT_SAMPLES)
    rows: list[np.ndarray] = []
    for sample_id in ids:
        try:
            output = np.asarray(
                model.predict_proba(np.expand_dims(cache[sample_id], 0)), dtype=np.float64
            )
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:160]}"
        if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] == 0:
            return None, f"unexpected predict_proba output shape {tuple(output.shape)}"
        rows.append(output[0])
    if not rows:
        return None, "no predictions were produced"
    return np.stack(rows), None


def _prediction_comparison(
    reference_probs: np.ndarray,
    incoming_probs: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    reference_predictions = np.argmax(reference_probs, axis=1)
    incoming_predictions = np.argmax(incoming_probs, axis=1)
    classes = int(max(reference_probs.shape[1], incoming_probs.shape[1]))
    reference_counts = np.bincount(reference_predictions, minlength=classes).astype(np.float64)
    incoming_counts = np.bincount(incoming_predictions, minlength=classes).astype(np.float64)
    reference_distribution = reference_counts / max(1.0, reference_counts.sum())
    incoming_distribution = incoming_counts / max(1.0, incoming_counts.sum())

    total_variation = 0.5 * float(np.abs(reference_distribution - incoming_distribution).sum())
    deltas = np.abs(reference_distribution - incoming_distribution)
    largest = int(np.argmax(deltas)) if deltas.size else 0

    reference_confidence = float(np.mean(np.max(reference_probs, axis=1)))
    incoming_confidence = float(np.mean(np.max(incoming_probs, axis=1)))

    def name(index: int) -> str:
        return class_names[index] if 0 <= index < len(class_names) else f"class_{index}"

    top_deltas = [
        {
            "class_index": int(index),
            "class_name": name(int(index)),
            "reference_share": _r(reference_distribution[index]),
            "incoming_share": _r(incoming_distribution[index]),
            "delta": _r(deltas[index]),
        }
        for index in np.argsort(-deltas)[:5]
    ]

    return {
        "total_variation": total_variation,
        "max_class_delta": float(deltas.max()) if deltas.size else 0.0,
        "largest_class_index": largest,
        "largest_class_name": name(largest),
        "class_specific": bool(total_variation >= CLASS_SHIFT_TV and deltas.max() >= CLASS_SHIFT_SINGLE),
        "top_class_deltas": top_deltas,
        "reference_confidence": reference_confidence,
        "incoming_confidence": incoming_confidence,
        "confidence_delta": reference_confidence - incoming_confidence,
        "reference_sample_count": int(reference_probs.shape[0]),
        "incoming_sample_count": int(incoming_probs.shape[0]),
        "reference_class_counts": [int(v) for v in reference_counts],
        "incoming_class_counts": [int(v) for v in incoming_counts],
    }


# =======================================================================================
# Source concentration
# =======================================================================================


def _source_concentration(
    incoming: LoadedDataset, reference: LoadedDataset | None
) -> dict[str, Any] | None:
    sample_count = len(incoming.samples)
    if sample_count < CONCENTRATION_MIN_SAMPLES:
        return None

    reference_values: dict[str, set[str]] = {"contributor": set(), "batch": set(), "source": set()}
    if reference is not None:
        for record in reference.samples:
            for kind, bucket in reference_values.items():
                value = getattr(record, f"{kind}_id", None)
                if value:
                    bucket.add(str(value))

    best: dict[str, Any] | None = None
    for kind in ("contributor", "batch", "source"):
        values = [
            str(getattr(record, f"{kind}_id"))
            for record in incoming.samples
            if getattr(record, f"{kind}_id", None)
        ]
        if not values:
            continue
        counts = Counter(values)
        value, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
        share = count / sample_count
        if share < CONCENTRATION_SHARE:
            continue
        is_new = bool(reference_values[kind]) and value not in reference_values[kind]
        reference_max_share = 0.0
        if reference is not None and reference_values[kind]:
            reference_counts = Counter(
                str(getattr(record, f"{kind}_id"))
                for record in reference.samples
                if getattr(record, f"{kind}_id", None)
            )
            reference_max_share = max(reference_counts.values()) / max(1, len(reference.samples))
        candidate = {
            "source_kind": kind,
            "source_value": value,
            "count": count,
            "sample_count": sample_count,
            "share": share,
            "reference_max_share": reference_max_share,
            "new_relative_to_reference": is_new,
            "suspicious": bool(is_new or reference_max_share < share - 0.20),
        }
        if best is None or candidate["share"] > best["share"]:
            best = candidate
    return best


# =======================================================================================
# Findings
# =======================================================================================


def _dataset_finding(
    asset_id: str,
    category: str,
    severity: Severity,
    confidence: float,
    reason: str,
    evidence: dict[str, Any],
    disposition: Disposition = Disposition.REVIEW,
) -> Finding:
    return Finding(
        asset_id=asset_id,
        category=category,
        severity=severity,
        confidence=_clamp01(confidence),
        reason=reason,
        evidence=evidence,
        recommended_disposition=disposition,
        module=MODULE,
    )


# =======================================================================================
# Public API
# =======================================================================================


def assess_distribution_shift(
    incoming: LoadedDataset,
    reference: LoadedDataset,
    model: ModelWrapper | None = None,
    *,
    settings: Settings | None = None,
    seed: int = 0,
) -> tuple[list[Finding], ModuleSummary]:
    """Compare an incoming split against a reference split and classify the change.

    ``model`` may be ``None``, white-box, or black-box. Only embeddings (white-box) and
    probabilities (both modes) are used; unavailable checks land in ``checks_unavailable``.
    """
    seed_everything(seed)
    settings = settings or get_settings()
    batch_size = max(1, min(16, int(getattr(settings, "batch_size", 8) or 8)))

    summary = ModuleSummary(module=MODULE)
    access = _access_level(model)
    summary.access_mode = access

    if incoming is None or not getattr(incoming, "samples", None):
        summary.status = "unavailable"
        summary.notes.append("Incoming split is empty; no shift assessment executed.")
        summary.limitations.append("No incoming samples were available.")
        return [], summary
    if reference is None or not getattr(reference, "samples", None):
        summary.status = "unavailable"
        summary.notes.append("Reference split is empty; no shift assessment executed.")
        summary.limitations.append(
            "Distribution shift is relative: without a reference split no comparison exists."
        )
        return [], summary

    incoming_profiles, incoming_cache, incoming_truncated, incoming_errors = _collect_acq(
        incoming, MAX_STATS_IMAGES, batch_size
    )
    reference_profiles, reference_cache, reference_truncated, reference_errors = _collect_acq(
        reference, MAX_STATS_IMAGES, batch_size
    )
    if not incoming_profiles or not reference_profiles:
        summary.status = "unavailable"
        summary.notes.append(
            "Acquisition statistics could not be computed for one of the splits "
            f"(incoming readable={len(incoming_profiles)}, "
            f"reference readable={len(reference_profiles)})."
        )
        summary.limitations.append("Unreadable images prevented the comparison.")
        return [], summary

    if incoming_truncated or reference_truncated:
        summary.limitations.append(
            "Large split(s): statistics were computed on deterministic stride samples."
        )
    if incoming_errors or reference_errors:
        summary.notes.append(
            f"{len(incoming_errors)} incoming and {len(reference_errors)} reference images "
            "could not be decoded and were excluded."
        )

    current = _acquisition_comparison(incoming_profiles, reference_profiles)
    same_split = incoming is reference
    stats_shift = float(current["stats_shift"])
    hist_distance = float(current["histogram_distance"])
    anomaly_fraction = float(current["anomaly_fraction"])
    consistent_fraction = float(current["consistent_fraction"])
    max_anomaly = float(current["max_anomaly_z"])

    checks: set[str] = {"acquisition_statistics", "hsv_histogram_distance"}
    feature_shift_method = "image_statistics"
    fd_value: float | None = None
    mmd_value: float | None = None
    embedding_failure: str | None = None

    if same_split:
        summary.limitations.append(
            "Incoming and reference are the same object; shift metrics are degenerate."
        )
        fd_value = mmd_value = None
    elif model is not None and access == AccessLevel.WHITE_BOX:
        embedding_result, embedding_failure = _embedding_shift(
            model, incoming_cache, reference_cache, seed
        )
        if embedding_result is not None:
            checks.add("feature_shift_embedding")
            feature_shift_method = "embedding_white_box"
            fd_value = float(embedding_result["frechet_normalized"])
            mmd_value = float(embedding_result["mmd"])
        elif embedding_failure:
            summary.notes.append(f"Embedding shift degraded: {embedding_failure}")
            summary.checks_unavailable.append(
                "feature_shift_embedding (white-box embeddings unavailable)"
            )
    else:
        reason = "black_box model" if model is not None else "no model"
        summary.checks_unavailable.append(
            f"feature_shift_embedding (requires a white-box model; {reason})"
        )

    # Statistic distances are always available and remain the fallback / cross-check.
    if feature_shift_method == "image_statistics":
        checks.add("feature_shift_image_statistics")

    prediction_metrics: dict[str, Any] | None = None
    if model is not None and not same_split:
        reference_probs, reference_failure = _predict_matrix(model, reference_cache)
        incoming_probs, incoming_failure = _predict_matrix(model, incoming_cache)
        if reference_probs is not None and incoming_probs is not None:
            if len(reference_probs) >= 8 and len(incoming_probs) >= 8:
                prediction_metrics = _prediction_comparison(
                    reference_probs, incoming_probs, list(incoming.class_names)
                )
                checks.add("class_prior_shift")
                checks.add("confidence_decay")
        else:
            failure = reference_failure or incoming_failure
            summary.checks_unavailable.append(
                f"class_prior_shift (model prediction failed: {failure or 'unknown error'})"
            )
    elif model is None:
        summary.checks_unavailable.append("class_prior_shift (requires a model)")

    # Volumetric signals.
    fd_notable = fd_value is not None and fd_value >= FD_NOTABLE
    fd_strong = fd_value is not None and fd_value >= FD_STRONG
    fd_mild = fd_value is not None and fd_value >= FD_MILD
    mmd_notable = mmd_value is not None and mmd_value >= MMD_NOTABLE
    mmd_strong = mmd_value is not None and mmd_value >= MMD_STRONG
    mmd_mild = mmd_value is not None and mmd_value >= MMD_MILD

    notable_shift = (
        stats_shift >= STATS_SHIFT_NOTABLE
        or hist_distance >= HIST_DISTANCE_NOTABLE
        or fd_notable
        or mmd_notable
    )
    strong_shift = (
        stats_shift >= STATS_SHIFT_STRONG
        or hist_distance >= HIST_DISTANCE_STRONG
        or fd_strong
        or mmd_strong
    )
    mild_shift = (
        stats_shift >= STATS_SHIFT_MILD
        or hist_distance >= HIST_DISTANCE_MILD
        or fd_mild
        or mmd_mild
    )
    global_shift = consistent_fraction >= GLOBAL_MIN_FRACTION and stats_shift >= STATS_SHIFT_NOTABLE
    localized = (
        anomaly_fraction > 0.0
        and anomaly_fraction <= LOCALIZED_MAX_FRACTION
        and max_anomaly >= max(ANOMALY_Z + 2.0, 5.0)
    )

    confidence_drop = 0.0
    class_specific = False
    class_shift_finding: Finding | None = None
    confidence_finding: Finding | None = None
    if prediction_metrics is not None:
        confidence_drop = float(prediction_metrics["confidence_delta"])
        class_specific = bool(prediction_metrics["class_specific"])
        if float(prediction_metrics["total_variation"]) >= CLASS_SHIFT_TV:
            severity = (
                Severity.HIGH if float(prediction_metrics["total_variation"]) >= 0.50 else Severity.MEDIUM
            )
            class_shift_finding = _dataset_finding(
                asset_id=f"incoming_dataset:class:{prediction_metrics['largest_class_name']}",
                category="class_prior_shift",
                severity=severity,
                confidence=_clamp01(0.4 + float(prediction_metrics["total_variation"])),
                reason=(
                    "the incoming split's predicted class distribution differs from the "
                    f"reference (TV={prediction_metrics['total_variation']:.2f}); largest "
                    f"change is class {prediction_metrics['largest_class_name']!r}."
                ),
                evidence={
                    "method": "prediction_histogram",
                    "total_variation": _r(float(prediction_metrics["total_variation"])),
                    "max_class_delta": _r(float(prediction_metrics["max_class_delta"])),
                    "largest_class_index": int(prediction_metrics["largest_class_index"]),
                    "largest_class_name": prediction_metrics["largest_class_name"],
                    "top_class_deltas": prediction_metrics["top_class_deltas"],
                    "reference_sample_count": prediction_metrics["reference_sample_count"],
                    "incoming_sample_count": prediction_metrics["incoming_sample_count"],
                },
            )
        if confidence_drop >= CONFIDENCE_DROP_NOTABLE:
            severity = (
                Severity.MEDIUM if confidence_drop >= CONFIDENCE_DROP_STRONG else Severity.LOW
            )
            confidence_finding = _dataset_finding(
                asset_id="incoming_dataset:confidence",
                category="confidence_decay",
                severity=severity,
                confidence=_clamp01(0.4 + confidence_drop),
                reason=(
                    "mean prediction confidence falls from "
                    f"{prediction_metrics['reference_confidence']:.3f} to "
                    f"{prediction_metrics['incoming_confidence']:.3f}; a gradual decay "
                    "without class-specific flips is consistent with operational drift."
                ),
                evidence={
                    "method": "mean_max_probability",
                    "reference_confidence": _r(float(prediction_metrics["reference_confidence"])),
                    "incoming_confidence": _r(float(prediction_metrics["incoming_confidence"])),
                    "confidence_delta": _r(confidence_drop),
                    "class_specific_shift": class_specific,
                },
                disposition=Disposition.ACCEPT,
            )

    concentration = _source_concentration(incoming, reference)
    concentration_finding: Finding | None = None
    concentration_is_manipulation = bool(
        concentration is not None
        and concentration["suspicious"]
        # A concentrated source that comes with a broad, smooth shift is still drift; it
        # becomes a manipulation signal only when the change is localised / class-specific,
        # or when a notable shift is *not* explained by a global acquisition change.
        and (localized or class_specific or (notable_shift and not global_shift))
    )
    if concentration is not None and concentration["suspicious"]:
        if concentration_is_manipulation:
            severity = Severity.HIGH if strong_shift else Severity.MEDIUM
            disposition = Disposition.QUARANTINE if strong_shift else Disposition.REVIEW
        else:
            severity = Severity.LOW
            disposition = Disposition.REVIEW
        concentration_finding = _dataset_finding(
            asset_id=f"incoming_dataset:source:{concentration['source_kind']}:{concentration['source_value']}",
            category="source_concentration",
            severity=severity,
            confidence=_clamp01(0.45 + 0.4 * float(concentration["share"])),
            reason=(
                f"{concentration['count']}/{concentration['sample_count']} incoming samples "
                f"come from one {concentration['source_kind']} "
                f"({concentration['source_value']!r}); single-source concentration can "
                "encode a targeted manipulation."
            ),
            evidence={
                "source_kind": concentration["source_kind"],
                "source_value": concentration["source_value"],
                "share": _r(float(concentration["share"])),
                "count": int(concentration["count"]),
                "sample_count": int(concentration["sample_count"]),
                "reference_max_share": _r(float(concentration["reference_max_share"])),
                "new_relative_to_reference": bool(concentration["new_relative_to_reference"]),
                "used_as_manipulation_signal": concentration_is_manipulation,
            },
            disposition=disposition,
        )

    manipulation_signals: list[str] = []
    if localized:
        manipulation_signals.append("localized_acquisition_anomaly")
    if class_specific:
        manipulation_signals.append("class_specific_prediction_flip")
    if concentration_is_manipulation:
        manipulation_signals.append("single_source_concentration")

    drift_signals: list[str] = []
    if global_shift:
        drift_signals.append("global_smooth_shift")
    if confidence_drop >= CONFIDENCE_DROP_NOTABLE and not class_specific:
        drift_signals.append("gradual_confidence_decay")
    if notable_shift:
        drift_signals.append("notable_feature_shift")

    if manipulation_signals:
        classification = "suspected_manipulation"
    elif drift_signals:
        classification = "operational_drift"
    elif mild_shift:
        classification = "mild_shift"
    else:
        classification = "none"

    findings: list[Finding] = []
    if classification == "suspected_manipulation":
        severity = Severity.HIGH
        disposition = Disposition.QUARANTINE
        confidence = _clamp01(
            0.55
            + 0.10 * len(manipulation_signals)
            + 0.10 * min(1.0, anomaly_fraction / max(LOCALIZED_MAX_FRACTION, 1e-9))
        )
    elif classification == "operational_drift":
        severity = Severity.MEDIUM if (strong_shift or global_shift) else Severity.LOW
        disposition = Disposition.REVIEW if severity is Severity.MEDIUM else Disposition.ACCEPT
        confidence = _clamp01(
            0.48
            + 0.08 * len(drift_signals)
            + 0.10 * min(1.0, stats_shift)
            + 0.10 * (1.0 if confidence_drop >= CONFIDENCE_DROP_NOTABLE else 0.0)
        )
    elif classification == "mild_shift":
        severity = Severity.LOW
        disposition = Disposition.ACCEPT
        confidence = 0.42
    else:
        severity = Severity.LOW
        disposition = Disposition.ACCEPT
        confidence = 0.30

    evidence: dict[str, Any] = {
        "classification": classification,
        "drift_vs_manipulation": classification,
        "signals": sorted(manipulation_signals + drift_signals),
        "manipulation_signals": sorted(manipulation_signals),
        "drift_signals": sorted(drift_signals),
        "feature_shift_method": feature_shift_method,
        "stats_shift": _r(stats_shift),
        "per_stat_z": current["per_stat_z"],
        "histogram_distance": _r(hist_distance),
        "hue_histogram_distance": _r(float(current["hue_histogram_distance"])),
        "value_histogram_distance": _r(float(current["value_histogram_distance"])),
        "anomaly_fraction": _r(anomaly_fraction),
        "consistent_fraction": _r(consistent_fraction),
        "max_anomaly_z": _r(max_anomaly),
        "global_shift": bool(global_shift),
        "localized_anomaly": bool(localized),
        "reference_samples_analyzed": len(reference_profiles),
        "incoming_samples_analyzed": len(incoming_profiles),
        "reference_mean_stats": current["reference_mean_stats"],
        "incoming_mean_stats": current["incoming_mean_stats"],
    }
    if fd_value is not None:
        evidence["frechet_normalized"] = _r(fd_value)
    if mmd_value is not None:
        evidence["mmd"] = _r(mmd_value)
    if prediction_metrics is not None:
        evidence["confidence_delta"] = _r(confidence_drop)
        evidence["reference_confidence"] = _r(float(prediction_metrics["reference_confidence"]))
        evidence["incoming_confidence"] = _r(float(prediction_metrics["incoming_confidence"]))
        evidence["predicted_class_tv"] = _r(float(prediction_metrics["total_variation"]))

    if classification != "none":
        reason = {
            "suspected_manipulation": (
                "distribution change is localised / class-specific / source-concentrated; "
                "this pattern is consistent with deliberate manipulation rather than drift."
            ),
            "operational_drift": (
                "distribution change is broad and smooth; signal is consistent with an "
                "operational/acquisition shift rather than an attack."
            ),
            "mild_shift": (
                "small but measurable distribution difference; below the actionable "
                "manipulation threshold."
            ),
        }[classification]
        findings.append(
            _dataset_finding(
                asset_id="incoming_dataset",
                category="distribution_shift",
                severity=severity,
                confidence=confidence,
                reason=reason,
                evidence=evidence,
                disposition=disposition,
            )
        )

    if localized:
        anomaly_scores = np.asarray(current["anomaly_scores"], dtype=np.float64)
        order = np.argsort(-anomaly_scores)
        flagged = [
            incoming_profiles[int(index)].sample_id
            for index in order
            if anomaly_scores[int(index)] >= max(ANOMALY_Z + 2.0, 5.0)
        ][:10]
        findings.append(
            _dataset_finding(
                asset_id="incoming_dataset:localized",
                category="localized_acquisition_anomaly",
                severity=Severity.MEDIUM,
                confidence=_clamp01(0.45 + 0.08 * max_anomaly),
                reason=(
                    f"{anomaly_fraction:.0%} of incoming images sit far from the reference "
                    "acquisition distribution while the rest look normal; this localisation "
                    "is suspicious."
                ),
                evidence={
                    "sample_ids": sorted(flagged),
                    "anomaly_fraction": _r(anomaly_fraction),
                    "max_anomaly_z": _r(max_anomaly),
                    "threshold_z": _r(max(ANOMALY_Z + 2.0, 5.0)),
                },
            )
        )

    if class_shift_finding is not None:
        findings.append(class_shift_finding)
    if confidence_finding is not None:
        findings.append(confidence_finding)
    if concentration_finding is not None:
        findings.append(concentration_finding)

    summary.checks_executed = sorted(checks)
    summary.checks_unavailable = sorted(set(summary.checks_unavailable))
    summary.notes.append(
        f"Compared {len(incoming_profiles)} incoming against "
        f"{len(reference_profiles)} reference images; classification={classification}."
    )
    if model is None:
        summary.notes.append(
            "No model supplied: shift used acquisition statistics only; prediction-based "
            "checks were skipped."
        )
    elif access == AccessLevel.BLACK_BOX:
        summary.notes.append(
            "Black-box model: embedding shift was skipped; probabilities were still used "
            "for class-prior and confidence checks."
        )
    summary.limitations.append(
        "Drift-vs-manipulation thresholds are heuristic and calibrated for CPU-only "
        "small/medium datasets; treat classifications as triage, not proof."
    )
    if same_split:
        summary.limitations.append(
            "The same object was passed as incoming and reference; no meaningful shift exists."
        )

    confidence = 0.60
    if "feature_shift_embedding" in checks:
        confidence += 0.15
    if prediction_metrics is not None:
        confidence += 0.10
    if incoming_truncated or reference_truncated:
        confidence -= 0.05
    if same_split:
        confidence = 0.0
    summary.confidence = _clamp01(confidence)
    summary.status = "partial" if summary.checks_unavailable else "ok"
    if same_split:
        summary.status = "partial"

    findings.sort(key=lambda finding: (finding.category, finding.asset_id))
    return findings[:MAX_FINDINGS], summary


__all__ = ["assess_distribution_shift"]
