"""Black-box models must audit without crashing and must say what they could not check."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_assure.core.models import AccessLevelError, ModelWrapper  # noqa: E402
from cv_assure.modules.model_integrity import BLACKBOX_NOTE, audit_model, build_probes  # noqa: E402


class TinyModel(torch.nn.Module):
    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1),
        )
        self.head = torch.nn.Linear(8, n_classes)

    def forward(self, x):  # noqa: D401 - torch module
        return self.head(self.features(x).flatten(1))


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "tiny.pt"
    model = TinyModel().eval()
    torch.manual_seed(0)
    traced = torch.jit.trace(model, torch.zeros(1, 3, 16, 16))
    traced.save(str(path))
    return path


@pytest.fixture()
def probes():
    return np.random.default_rng(0).integers(0, 256, (4, 16, 16, 3), dtype=np.uint8)


def test_white_box_audit(artifact, probes):
    wrapper = ModelWrapper.load(artifact, access_level="white_box", input_shape=(1, 3, 16, 16))
    findings, summary = audit_model(wrapper, probe_images=probes)
    assert summary.access_mode is not None
    assert "artifact_sha256" in summary.checks_executed
    assert summary.checks_unavailable == []
    assert 0.0 <= summary.confidence <= 1.0


def test_digest_mismatch_is_critical(artifact, probes):
    wrapper = ModelWrapper.load(artifact, access_level="white_box", input_shape=(1, 3, 16, 16))
    findings, _summary = audit_model(
        wrapper, probe_images=probes, expected_sha256="f" * 64
    )
    substitution = [f for f in findings if f.category == "model.substitution"]
    assert substitution, "a digest mismatch must produce a finding"
    assert substitution[0].severity.value == "CRITICAL"
    assert substitution[0].recommended_disposition.value == "QUARANTINE"


def test_black_box_audit_never_raises(artifact, probes):
    wrapper = ModelWrapper.load(artifact, access_level="black_box", input_shape=(1, 3, 16, 16))
    findings, summary = audit_model(wrapper, probe_images=probes)
    assert isinstance(findings, list)
    assert BLACKBOX_NOTE in summary.checks_unavailable
    assert "behavioural_fingerprint" in summary.checks_executed
    assert summary.limitations


def test_black_box_denies_white_box_operations(artifact, probes):
    wrapper = ModelWrapper.load(artifact, access_level="black_box", input_shape=(1, 3, 16, 16))
    with pytest.raises(AccessLevelError):
        wrapper.get_weights()
    with pytest.raises(AccessLevelError):
        wrapper.get_activations(probes)


def test_black_box_baseline_comparison(artifact, probes):
    wrapper = ModelWrapper.load(artifact, access_level="black_box", input_shape=(1, 3, 16, 16))
    _findings, summary = audit_model(wrapper, probe_images=probes)
    # A baseline that disagrees with every probe must be reported, not silently accepted.
    baseline = {
        "predicted_class": ((wrapper.predict_proba(probes).argmax(axis=1) + 1) % 3).tolist(),
        "confidence": [0.99] * probes.shape[0],
        "probe_count": probes.shape[0],
    }
    findings, _summary = audit_model(
        wrapper, probe_images=probes, baseline_fingerprint=baseline
    )
    assert any(f.category == "model.fingerprint_mismatch" for f in findings)


def test_probe_battery_is_deterministic(artifact):
    wrapper = ModelWrapper.load(artifact, access_level="white_box", input_shape=(1, 3, 16, 16))
    assert np.array_equal(
        build_probes(wrapper, 8, 0), build_probes(wrapper, 8, 0)
    )
