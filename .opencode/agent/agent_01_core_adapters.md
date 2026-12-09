# Agent 1 — Core & Adapters (Wave 1)

## Mission
Own the contracts every later module compiles against. Nothing downstream may be written
until `cv_assure/core/schemas.py` is final.

## Owned files
- `pyproject.toml`
- `cv_assure/__init__.py`
- `cv_assure/core/__init__.py`
- `cv_assure/core/schemas.py`
- `cv_assure/core/config.py`
- `cv_assure/core/datasets.py`
- `cv_assure/core/models.py`

## Contracts
`schemas.py` defines `SampleRecord`, `Finding`, `Severity`, `Disposition`, `AccessLevel`,
`SourceRiskAssessment`, `ModuleSummary`, `InferenceEnvelope`, `AuditEntry`,
`CoverageStatement`, `AuditRef`, `ReportSignature`, `AssuranceReport`, plus
`canonical_json`, `digest_bytes`, `digest_text`, `digest_file`, `utcnow`, `GENESIS_HASH`.

Rules:
- `Finding.module` exists (default `"core"`) because the dashboard filters on it.
- `canonical_json` is the only serialiser used before hashing or signing.
- `Finding.confidence` is bounded to `[0, 1]`; `Severity`/`Disposition` are string enums.
- `AssuranceReport.recount()` recomputes `severity_counts`.
- No network, no telemetry, no clock inside canonical bytes except `created_at`.

## Dataset adapters
- COCO JSON and YOLO (`data.yaml` + `images/` + `labels/`).
- Boxes are normalised to `[x1, y1, x2, y2]` in `[0, 1]` for both formats.
- `load_dataset(path, fmt, metadata_csv=...)` returns `LoadedDataset` with sorted samples,
  `iter_batches(batch_size)` and provenance from optional `image_id,contributor_id,batch_id,source_id` CSV.
- Data-quality problems are recorded in `LoadedDataset.issues`, never raised.
- `phash`, `dhash`, `hamming` live here: `imagehash` is not installed and cannot be
  installed offline. Pure numpy/scipy implementations only.

## Model wrapper
`ModelWrapper.load(path, access_level="white_box"|"black_box")` over TorchScript/pickled
`nn.Module` or ONNX (CPU execution provider only).
- `predict`, `predict_proba`, `get_weight_digest`, `get_weights`, `get_activations`.
- `get_weights`/`get_activations` raise `AccessLevelError` in black-box mode.
- Forward hooks do not work on TorchScript, so activations fall back to invoking
  submodules directly; 4-D maps are global-average-pooled and the widest non-input map wins.
- ONNX artifacts exported with a static batch of 1 are fanned out one item at a time.

## Acceptance
`python -m compileall cv_assure` clean; a smoke script loads both formats, hashes images,
loads torch and ONNX models, predicts, extracts activations, and round-trips every schema.
