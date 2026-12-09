"""Deterministic, offline attack injectors used to prove the scanners work."""

from __future__ import annotations

__all__ = [
    "generate_synthetic_dataset",
    "inject_duplicates_ood",
    "inject_label_flip",
    "inject_log_tamper",
    "inject_model_swap",
    "inject_trigger",
    "run_benchmark",
]
