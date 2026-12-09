"""Core engine: contracts, configuration, dataset adapters, model wrapper."""

from __future__ import annotations

from .config import Settings, get_settings, seed_everything
from .datasets import (
    COCODatasetAdapter,
    DatasetError,
    LoadedDataset,
    YOLODatasetAdapter,
    dhash,
    hamming,
    load_dataset,
    phash,
)
from .models import AccessLevelError, ModelError, ModelWrapper
from .schemas import (
    AccessLevel,
    AssuranceReport,
    CoverageStatement,
    Disposition,
    Finding,
    InferenceEnvelope,
    ModuleSummary,
    SampleRecord,
    Severity,
    SourceRiskAssessment,
    canonical_json,
    digest_bytes,
    digest_file,
)

__all__ = [
    "AccessLevel",
    "AccessLevelError",
    "AssuranceReport",
    "COCODatasetAdapter",
    "CoverageStatement",
    "DatasetError",
    "Disposition",
    "Finding",
    "InferenceEnvelope",
    "LoadedDataset",
    "ModelError",
    "ModelWrapper",
    "ModuleSummary",
    "SampleRecord",
    "Settings",
    "Severity",
    "SourceRiskAssessment",
    "YOLODatasetAdapter",
    "canonical_json",
    "dhash",
    "digest_bytes",
    "digest_file",
    "get_settings",
    "hamming",
    "load_dataset",
    "phash",
    "seed_everything",
]
