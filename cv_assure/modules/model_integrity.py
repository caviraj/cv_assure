"""Model integrity: substitution, white-box tampering, and black-box backdoors.

Three things this module refuses to do: crash when the model is opaque, claim a check it
could not run, or pretend a heuristic is a proof.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cv_assure.core.config import Settings, get_settings, seed_everything
from cv_assure.core.models import AccessLevelError, ModelWrapper
from cv_assure.core.schemas import (
    AccessLevel,
    Disposition,
    Finding,
    ModuleSummary,
    Severity,
)

MODULE = "model_integrity"
BLACKBOX_NOTE = "white_box_checks: UNAVAILABLE (black-box mode)"


def _finding(
    asset_id: str,
    category: str,
    severity: Severity,
    confidence: float,
    reason: str,
    evidence: dict[str, Any] | None = None,
    disposition: Disposition | None = None,
) -> Finding:
    if disposition is None:
        disposition = {
            Severity.CRITICAL: Disposition.QUARANTINE,
            Severity.HIGH: Disposition.QUARANTINE,
            Severity.MEDIUM: Disposition.REVIEW,
            Severity.LOW: Disposition.ACCEPT,
        }[severity]
    return Finding(
        asset_id=asset_id,
        category=category,
        severity=severity,
        confidence=float(min(max(confidence, 0.0), 1.0)),
        reason=reason,
        evidence=evidence or {},
        recommended_disposition=disposition,
        module=MODULE,
    )


# --------------------------------------------------------------------------------------
# Probe battery
# --------------------------------------------------------------------------------------


def build_probes(model: ModelWrapper, count: int, seed: int) -> np.ndarray:
    """Deterministic edge-case probes: gradients, checkerboards, flats, noise."""
    _, channels, height, width = model.input_shape
    channels = channels or 3
    rng = np.random.default_rng(seed)
    probes: list[np.ndarray] = []

    def blank() -> np.ndarray:
        return np.zeros((height, width, channels), dtype=np.uint8)

    ramp_x = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    ramp_y = ramp_x.T
    for ch in range(channels):
        img = blank()
        img[..., ch] = ramp_x
        probes.append(img)
        img = blank()
        img[..., ch] = ramp_y
        probes.append(img)

    for freq in (2, 4, 8):
        yy, xx = np.mgrid[0:height, 0:width]
        board = (((yy // max(1, height // freq)) + (xx // max(1, width // freq))) % 2) * 255
        probes.append(np.repeat(board[..., None], channels, axis=2).astype(np.uint8))

    for level in (0, 64, 128, 192, 255):
        probes.append(np.full((height, width, channels), level, dtype=np.uint8))

    while len(probes) < max(count, 8):
        probes.append(rng.integers(0, 256, (height, width, channels), dtype=np.uint8))

    return np.stack(probes[: max(count, 8)])


def _entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum(axis=-1).mean() / math.log(p.shape[-1]))


def _mad(values: np.ndarray) -> float:
    median = float(np.median(values))
    return float(np.median(np.abs(values - median))) * 1.4826


def _patch(image: np.ndarray, x: int, y: int, size: int, value: int) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    x2, y2 = min(w, x + size), min(h, y + size)
    out[y:y2, x:x2, :] = value
    return out


# --------------------------------------------------------------------------------------
# White-box checks
# --------------------------------------------------------------------------------------


def _parameter_stats(model: ModelWrapper) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for name, array in model.get_weights().items():
        flat = np.asarray(array, dtype=np.float64).ravel()
        if flat.size == 0:
            continue
        std = float(flat.std()) or 1.0
        mean_abs = float(np.abs(flat).mean()) or 1e-12
        stats[name] = {
            "l2": float(np.linalg.norm(flat)),
            "kurtosis": float(((flat - flat.mean()) ** 4).mean() / (std**4 + 1e-12)),
            "dead_ratio": float((np.abs(flat) < 1e-6).mean()),
            "hyperactive_ratio": float((np.abs(flat) > 3 * mean_abs).mean()),
            "size": int(flat.size),
        }
    return stats


def _neural_cleanse_lite(
    model: ModelWrapper, probes: np.ndarray, settings: Settings
) -> dict[int, float]:
    """Gradient-free patch search. Score = smallest patch that steers probes to a class.

    Not the full Neural Cleanse optimisation: it is a bounded grid search, which is why the
    finding is HIGH rather than CRITICAL and the limitation is reported.
    """
    base = model.predict_proba(probes)
    n_classes = int(base.shape[1])
    height, width = probes.shape[1], probes.shape[2]
    steps = max(8, int(settings.neural_cleanse_steps) // max(1, n_classes))

    scores: dict[int, float] = {}
    for target in range(n_classes):
        others = np.where(base.argmax(axis=1) != target)[0]
        if others.size == 0:
            scores[target] = 1.0
            continue
        subset = probes[others]
        best: float | None = None
        tried = 0
        for frac in (0.10, 0.20, 0.30):
            size = max(2, int(round(min(height, width) * frac)))
            positions = [
                (x, y)
                for y in (0, (height - size) // 2, max(0, height - size))
                for x in (0, (width - size) // 2, max(0, width - size))
            ]
            for value in (0, 255, 128):
                for x, y in positions:
                    if tried >= steps:
                        break
                    tried += 1
                    patched = np.stack([_patch(p, x, y, size, value) for p in subset])
                    preds = model.predict_proba(patched).argmax(axis=1)
                    rate = float((preds == target).mean())
                    if rate >= 0.5:
                        l1 = (size * size * len(subset) * abs(value - 128)) / 255.0
                        l1_norm = l1 / (height * width * len(subset))
                        best = l1_norm if best is None else min(best, l1_norm)
        scores[target] = best if best is not None else 1.0
    return scores


def _white_box_checks(
    model: ModelWrapper,
    settings: Settings,
    seed: int,
    reference_model: ModelWrapper | None,
    probes: np.ndarray,
) -> tuple[list[Finding], dict[str, Any], list[str], list[str]]:
    findings: list[Finding] = []
    executed: list[str] = []
    limitations: list[str] = []

    try:
        stats = _parameter_stats(model)
        executed.append("parameter_statistics")
    except AccessLevelError:
        stats = {}
        limitations.append("parameter statistics unavailable")

    if reference_model is not None and stats:
        try:
            ref = _parameter_stats(reference_model)
        except AccessLevelError:
            ref = {}
        shared = sorted(set(stats) & set(ref))
        if shared:
            deviations = [
                abs(stats[n]["l2"] - ref[n]["l2"]) / (ref[n]["l2"] + 1e-12) for n in shared
            ]
            median_dev = float(np.median(deviations))
            if median_dev > 0.25:
                findings.append(
                    _finding(
                        "parameters",
                        "model.parameter_drift",
                        Severity.HIGH,
                        0.75,
                        f"layer L2 norms deviate from the reference by a median of {median_dev:.0%}",
                        {"median_relative_deviation": median_dev, "layers": len(shared)},
                    )
                )
            elif median_dev > 0.10:
                findings.append(
                    _finding(
                        "parameters",
                        "model.parameter_drift",
                        Severity.MEDIUM,
                        0.6,
                        f"parameter norms differ from the reference (median {median_dev:.0%})",
                        {"median_relative_deviation": median_dev},
                    )
                )
            executed.append("reference_parameter_comparison")

    try:
        activations = model.get_activations(probes)
        executed.append("activation_statistics")
        act_std = float(np.asarray(activations).std())
        if act_std < 1e-6:
            findings.append(
                _finding(
                    "activations",
                    "model.dead_activations",
                    Severity.MEDIUM,
                    0.5,
                    "all probes produce near-identical activations (possible collapsed model)",
                    {"activation_std": act_std},
                )
            )
    except AccessLevelError:
        limitations.append("activation statistics unavailable")
    except Exception as exc:  # noqa: BLE001 - introspection is best effort
        limitations.append(f"activation statistics failed: {exc!r}")

    try:
        scores = _neural_cleanse_lite(model, probes, settings)
        executed.append("trigger_reconstruction")
        values = np.array([v for v in scores.values() if v < 1.0])
        if values.size >= 2:
            med = float(np.median(values))
            mad = _mad(values) or 1e-9
            anomalous = {
                int(k): float(v) for k, v in scores.items() if (v - med) / mad > settings.neural_cleanse_mad
            }
            if anomalous:
                findings.append(
                    _finding(
                        "class:" + ",".join(str(k) for k in sorted(anomalous)),
                        "model.backdoor_trigger",
                        Severity.HIGH,
                        0.7,
                        "small patches flip a disproportionate share of inputs to "
                        + ", ".join(f"class {k}" for k in sorted(anomalous)),
                        {
                            "mask_l1_norm": anomalous,
                            "median": med,
                            "mad": mad,
                            "mad_threshold": settings.neural_cleanse_mad,
                        },
                    )
                )
        else:
            limitations.append(
                "no class reached the 50% patch-flip criterion; trigger reconstruction "
                "inconclusive (tiny probe battery)"
            )
    except AccessLevelError:
        limitations.append("trigger reconstruction unavailable")
    except Exception as exc:  # noqa: BLE001
        limitations.append(f"trigger reconstruction failed: {exc!r}")

    return findings, stats, executed, limitations


# --------------------------------------------------------------------------------------
# Black-box checks
# --------------------------------------------------------------------------------------


def _fingerprint(probes: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    return {
        "predicted_class": probs.argmax(axis=1).tolist(),
        "confidence": [round(float(v), 4) for v in probs.max(axis=1)],
        "probe_count": int(probes.shape[0]),
    }


def _black_box_checks(
    model: ModelWrapper,
    settings: Settings,
    seed: int,
    probes: np.ndarray,
    baseline_fingerprint: dict[str, Any] | None,
    unavailable: list[str],
) -> tuple[list[Finding], dict[str, Any], list[str], list[str]]:
    findings: list[Finding] = []
    executed: list[str] = []
    limitations: list[str] = []

    for method in ("get_weights", "get_activations"):
        try:
            getattr(model, method)(probes)
        except AccessLevelError:
            if BLACKBOX_NOTE not in unavailable:
                unavailable.append(BLACKBOX_NOTE)
        except Exception:  # noqa: BLE001 - presence is what matters, not the result
            pass

    probs = model.predict_proba(probes)
    fingerprint = _fingerprint(probes, probs)
    executed.append("behavioural_fingerprint")

    clean_preds = probs.argmax(axis=1)
    clean_dominance = float(np.bincount(clean_preds).max() / clean_preds.size)

    if baseline_fingerprint:
        baseline = np.asarray(baseline_fingerprint.get("predicted_class", []), dtype=int)
        if baseline.size == probs.shape[0]:
            agreement = float((baseline == probs.argmax(axis=1)).mean())
            if agreement < 0.5:
                findings.append(
                    _finding(
                        "fingerprint",
                        "model.fingerprint_mismatch",
                        Severity.HIGH,
                        0.8,
                        f"only {agreement:.0%} of probes agree with the baseline fingerprint",
                        {"agreement": agreement, "probes": int(baseline.size)},
                    )
                )
            executed.append("fingerprint_comparison")

    try:
        rng = np.random.default_rng(seed)
        augments = max(2, int(settings.strip_superimpose))
        entropies = []
        augmented_preds: list[int] = []
        for probe in probes:
            stack = []
            for _ in range(augments):
                donor = probes[int(rng.integers(0, probes.shape[0]))]
                blended = (0.5 * probe.astype(np.float32) + 0.5 * donor.astype(np.float32)).astype(
                    np.uint8
                )
                stack.append(blended)
            aug_probs = model.predict_proba(np.stack(stack))
            augmented_preds.extend(int(v) for v in aug_probs.argmax(axis=1))
            entropies.append(_entropy(aug_probs))
        mean_entropy = float(np.mean(entropies))
        executed.append("strip_entropy")

        # STRIP's signature is not "the model is confident": it is "superposition collapses
        # every input onto one class even though clean inputs are spread out". Without the
        # dominance comparison a small, merely overconfident model is falsely accused.
        aug_dominance = float(
            np.bincount(np.asarray(augmented_preds)).max() / len(augmented_preds)
        )
        if (
            mean_entropy < settings.strip_entropy_floor
            and aug_dominance >= 0.8
            and clean_dominance < 0.6
        ):
            findings.append(
                _finding(
                    "strip",
                    "model.strip_low_entropy",
                    Severity.HIGH,
                    0.65,
                    f"prediction entropy stays at {mean_entropy:.2f} under superimposed "
                    f"noise while {aug_dominance:.0%} of augmented probes collapse onto one "
                    "class, which is the signature of a backdoored model",
                    {
                        "mean_entropy": mean_entropy,
                        "floor": settings.strip_entropy_floor,
                        "augmented_dominance": aug_dominance,
                        "clean_dominance": clean_dominance,
                    },
                )
            )
        elif clean_dominance >= 0.9:
            limitations.append(
                f"model predicts one class for {clean_dominance:.0%} of the probe battery; "
                "STRIP cannot distinguish a backdoor from a degenerate model"
            )
    except Exception as exc:  # noqa: BLE001
        limitations.append(f"STRIP failed: {exc!r}")

    limitations.append("black-box checks are behavioural; they cannot prove absence of a backdoor")
    return findings, fingerprint, executed, limitations


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def audit_model(
    model: ModelWrapper,
    *,
    expected_sha256: str | None = None,
    reference_model: ModelWrapper | None = None,
    probe_images: np.ndarray | None = None,
    baseline_fingerprint: dict[str, Any] | None = None,
    settings: Settings | None = None,
    seed: int = 0,
) -> tuple[list[Finding], ModuleSummary]:
    settings = settings or get_settings()
    seed_everything(seed)

    findings: list[Finding] = []
    executed: list[str] = ["artifact_sha256"]
    unavailable: list[str] = []
    limitations: list[str] = []

    digest = model.get_weight_digest()
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        findings.append(
            _finding(
                digest[:16],
                "model.substitution",
                Severity.CRITICAL,
                1.0,
                "artifact SHA-256 does not match the signed manifest",
                {"expected": expected_sha256, "actual": digest, "path": str(model.path)},
            )
        )

    probes = (
        np.asarray(probe_images)
        if probe_images is not None
        else build_probes(model, settings.blackbox_probe_count, seed)
    )

    if model.access_level == AccessLevel.WHITE_BOX:
        wb_findings, stats, wb_exec, wb_limits = _white_box_checks(
            model, settings, seed, reference_model, probes
        )
        findings.extend(wb_findings)
        executed.extend(wb_exec)
        limitations.extend(wb_limits)
        layers = len(stats)
    else:
        if baseline_fingerprint is None and reference_model is not None:
            try:
                baseline_fingerprint = _fingerprint(probes, reference_model.predict_proba(probes))
            except Exception as exc:  # noqa: BLE001 - reference is optional evidence
                limitations.append(f"reference fingerprint unavailable: {exc!r}")
        bb_findings, fingerprint, bb_exec, bb_limits = _black_box_checks(
            model, settings, seed, probes, baseline_fingerprint, unavailable
        )
        if baseline_fingerprint is None:
            unavailable.append(
                "fingerprint_comparison (UNAVAILABLE: no baseline fingerprint or reference model)"
            )
        findings.extend(bb_findings)
        executed.extend(bb_exec)
        limitations.extend(bb_limits)
        layers = 0

    confidence = 0.85 if model.access_level == AccessLevel.WHITE_BOX else 0.55
    status = "ok" if not unavailable else "partial"

    notes = [f"artifact sha256 {digest[:16]}\u2026", f"{len(findings)} finding(s)"]
    if model.access_level == AccessLevel.WHITE_BOX:
        notes.append(f"{layers} parameter tensors inspected")
    else:
        notes.append(f"{len(probes)} probes fingerprinted")

    summary = ModuleSummary(
        module=MODULE,
        status=status,
        access_mode=model.access_level,
        checks_executed=executed,
        checks_unavailable=unavailable,
        confidence=confidence,
        notes=notes,
        limitations=limitations,
    )
    return findings, summary


__all__ = ["audit_model", "build_probes"]
