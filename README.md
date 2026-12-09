# cv-assure

Offline computer-vision security and assurance framework: audit training data, model
artifacts, inference provenance and distribution shift on a single air-gapped workstation.

Everything runs locally. There are no network calls, no CDN assets, no external APIs and no
model-weight downloads at runtime. The only bundled binary is a 3.7 MB ImageNet-pretrained
MobileNetV3-small feature extractor (`cv_assure/assets/mobilenet_v3_small_features.onnx`),
exported once from a local torchvision cache.

## Install

```bash
python -m pip install --no-index --find-links ./wheelhouse -e .
```

All runtime dependencies are pinned in `pyproject.toml` and must be present in the local
wheelhouse. The dashboard bundle in `frontend/dist` is committed, so Node is only needed to
rebuild the UI.

## Quick start

```bash
# Audit a COCO dataset with provenance metadata and a local model.
cv-assure scan \
  --dataset data/coco/ann.json --format coco \
  --metadata data/coco/metadata.csv \
  --model data/model.pt \
  --model-sha256 <expected sha256 from the reference manifest> \
  --out report.json

# Verify the tamper-evident audit log.
cv-assure verify-logs --logs audit.jsonl --pubkey keys/ed25519.pub

# Serve the analyst dashboard on localhost only.
cv-assure serve --report report.json
```

Exit codes are deterministic: `0` accept, `1` review, `2` quarantine.

## Modules

| Module | What it does |
| --- | --- |
| `core.datasets` | COCO/YOLO adapters, provenance metadata, pHash/dHash, memory-mapped analysis cache |
| `core.models` | TorchScript/PyTorch/ONNX wrapper, white-box vs black-box detection, CPU/CUDA auto-selection, pre-bundled ONNX backbone |
| `modules.data_integrity` | Duplicate flooding (pHash + dHash + FFT signature + backbone cosine), Confident-Learning label audit, geometry checks, kNN OOD, spatial FFT trigger detection, PCA/ICA activation clustering, source-risk aggregation |
| `modules.model_integrity` | SHA-256 substitution check, parameter/activation statistics, Neural-Cleanse-style trigger reconstruction, behavioural fingerprinting, STRIP |
| `modules.provenance` | Canonical Ed25519 inference envelopes with sequence, nonce and hash chaining; offline verifier for edits, deletions and replay |
| `modules.dist_shift` | HSV/illumination histograms, blur/contrast/noise, MMD/Fréchet feature shift, drift-vs-manipulation classification, calibrated score |
| `modules.governance` | Findings, hash-chained signed `.jsonl` audit log, report builder/signature, coverage statement |

Every finding carries `asset_id`, `category`, `severity`, `confidence`, `reason`, `evidence`
and `recommended_disposition`.

## Dashboard

`cv-assure serve` binds to `127.0.0.1` and exposes:

- `GET /api/report`, `/api/findings?severity=&module=&source=`, `/api/sources`
- `GET /api/image/{asset}` and `/api/overlay/{asset}` (annotation boxes + high-frequency heatmap)
- `GET /api/audit/verify`, `POST /api/disposition`

The React/Tailwind UI filters findings by severity, module and source, renders bounding boxes
and a trigger-evidence heatmap, and records analyst dispositions into the signed audit log.

## Schemas

On-disk reports follow PRD §7.1 (`report_id`, `generated_at_utc`, `summary`,
`source_risk_assessments`, `coverage_and_limitations`). Inference envelopes expose the PRD
§7.2 view through `InferenceEnvelope.to_prd_dict()` (`utc_timestamp`, `input_sha256`,
`output_payload`, `signature_ed25519`). Internal field names remain accepted on load, and
signing always covers the hash-stable internal representation.

## Reproducible red-team benchmark

```bash
python redteam/run_benchmark.py --seed 0
python -m pytest -q
```

The benchmark builds a deterministic synthetic COCO/YOLO fixture plus a small CPU model, then
injects a configurable 5–10% trigger patch, a systematic label flip, near-duplicate/OOD
images, a model swap and an audit-log tamper/replay. It gates on recall ≥ 0.85 for
data/model attacks and 100% detection for provenance tampering.

The fixture is synthetic rather than a downloaded COCO/VOC/CIFAR subset because the hard
constraint is zero network access: no public dataset is fetched or vendored. Any COCO/YOLO
dataset can be supplied to the CLI unchanged.

## Tests

`python -m pytest -q` covers the end-to-end CLI, report signature/audit chain, black-box
fallback, PRD schema round-trip, dashboard API, visual-evidence endpoint, source filtering,
memory-mapped cache and crypto rejection paths.
