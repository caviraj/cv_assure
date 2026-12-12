# Subagent 8: Production Full-Parity Web Platform (Online Hosted + Offline Self-Hosted)

## Role

You are a Principal Full-Stack & Design Engineer upgrading cv-assure v2.0 (34/34 pytest
passing, FastAPI backend, React 19 + TypeScript + Tailwind 4 frontend) into a
production-grade Computer Vision Security & Assurance web platform.

## Core Product Vision

cv-assure is a single unified production system that runs identically in two environments:

- **Online Web Platform:** Users upload their own CV datasets (.zip COCO/YOLO), optional
  models (.pt/.onnx), optional reference datasets, and policies to execute the complete v2.0
  assurance pipeline directly in the browser — full diagnostics, actionable remediation
  suggestions, one-click clean dataset sanitization & download, regression diffing, and
  signed cryptographic exports.
- **Offline / Air-Gapped Deployment:** The exact same engine can be deployed 100% offline via
  CLI or Docker, presented professionally as "Run Offline (Air-Gapped)".

**CRITICAL FRAMING RULE:** Never label the online app as a "Demo", "Sandbox", or "Prototype".
Every CLI feature must work natively in the web interface with full production polish.

## Hard Constraints

- **Zero Regressions:** all 34 tests in `tests/` and `python redteam/run_benchmark.py --seed 0`
  must continue to pass.
- **Offline-First Core Preserved:** `cv_assure/` modules stay 100% offline with zero outbound
  network calls.
- **Windows Build Compatibility:** keep the `rollup -> @rollup/wasm-node` override in
  `frontend/package.json` so `npm run build` succeeds under Smart App Control.
- **No External CDN Assets:** self-contained bundle (system/monospace font stack, inline SVG
  icons — no external font or icon CDNs).

## Part 1: Full-Parity Production Backend (`backend/main.py`, `backend/routes.py`)

### 1.1 Public Deployment & Clean Boot

- `CV_ASSURE_PUBLIC_MODE=1` (default 0) and `CV_ASSURE_MAX_UPLOAD_MB` (default 100).
- Public mode allows binding `0.0.0.0` (e.g. port 7860). Mode 0 keeps the strict
  `127.0.0.1` loopback guard for `cv-assure serve`.
- `create_app()` boots cleanly without a pre-existing `report.json`.
- Auto-clean the previous scan workspace on each new scan so disk usage stays bounded.

### 1.2 Full-Parity API

- `GET /api/status` → `{"mode": "online"|"offline", "version": "2.0.0", "has_report": bool,
  "max_upload_mb": int}`.
- `POST /api/scan` (multipart): `dataset_zip` (required), `format` (`coco`|`yolo`),
  `model_file` (optional), `model_sha256`, `metadata_csv`, `reference_zip`, `policy_file`,
  `black_box`, `seed`. Guards: `CV_ASSURE_MAX_UPLOAD_MB` → 413; zip-slip (`..`/absolute) → 400;
  > 500 files per archive → 400. Runs the full pipeline (data integrity + spectral + dist shift
  + model integrity + policy + Ed25519 signing + hash-chained audit), updates active state,
  returns the report summary JSON.
- `POST /api/remediate`: body `{"exclude_dispositions": ["QUARANTINE"],
  "exclude_sources": []}`. Runs `export_clean_dataset()`, signs the manifest with the session
  key, appends the audit event, zips the clean dataset + manifest, streams
  `application/zip` with `Content-Disposition: attachment; filename="cv_assure_clean_dataset.zip"`.
- `POST /api/diff`: multipart `baseline_report` (.json). Runs `diff_reports()` against the
  active report; returns structured diff JSON.
- `GET /api/export/bundle`: streams a `.zip` with signed `report.json`, `audit.jsonl`,
  `audit.jsonl.head`, and `ed25519.pub`.
- Keep existing endpoints working: `GET /api/report`, `/api/findings`, `/api/sources`,
  `/api/image/{asset_id}`, `/api/overlay/{asset_id}`, `/api/audit/verify`,
  `POST /api/disposition`, `GET /api/export/html`, `GET /api/export/sarif`.

## Part 2: High-Craft, Non-AI-Generic Frontend (`frontend/src/`)

### 2.1 Visual Direction

Avoid generic AI UI tropes: NO purple/indigo/cyan glowing gradients, neon shadows,
glassmorphism, emoji icons, or hype copy.

Target: **Precision Security Instrument** (Linear / Stripe Docs / Datadog Security).
- Canvas `#090B0E`; elevated panels `#11141A`, `#161A22`; 1px `#222732` hairlines.
- Text `#F1F5F9` primary, `#94A3B8` secondary.
- Monospace (`ui-monospace, SFMono-Regular, Menlo, monospace`) for hashes, SHA-256, risk
  scores, exit codes, CLI/Docker commands.
- Semantic colors only for security states: Emerald `#10B981` ACCEPT, Amber `#F59E0B`
  REVIEW, Crimson `#EF4444` QUARANTINE.
- Minimal 16px inline SVG stroke icons.

### 2.2 Views & Full Feature Parity

- **Top nav:** wordmark + v2.0 badge + environment pill (ONLINE / AIR-GAPPED LOCAL); actions
  New Audit, Run Offline (Air-Gapped) modal, and (when a report is loaded) Export dropdown
  (HTML Dossier, SARIF 2.1.0, Signed Audit Bundle .zip).
- **Audit Configurator** (initial when no report, or via New Audit): technical headline +
  one-line description; primary panel with dataset .zip drag-and-drop + COCO/YOLO toggle;
  optional model artifact + expected SHA-256 + White-Box/Black-Box toggle; collapsible
  Advanced Options (metadata CSV, reference dataset .zip, custom policy .yaml); Run Full
  Audit button with inline progress. Side panel "Strict Privacy? Run 100% Offline" with
  copyable Docker + Python CLI commands. Capabilities strip: Data Integrity, Backdoor &
  Spectral SVD, Model Integrity, Distribution Shift, Cryptographic Provenance, Policy &
  Remediation.
- **Assurance Console** (after scan): actionable recommendations banner; 6 tabs:
  - Summary: verdict seal, policy evaluation (violations & waivers), severity counts, module
    health table, Ed25519 audit-chain status.
  - Findings: filter by severity/module/source; inspect image, bbox overlay, trigger heatmap,
    evidence JSON; record analyst disposition.
  - Sources: ranked contributor/batch/source risk + recommended dispositions.
  - Remediation: select dispositions to exclude and/or high-risk sources, preview removal
    count, "Sanitize & Download Clean Dataset (.zip)" → `POST /api/remediate`.
  - Regression Diff: upload previous report.json → `POST /api/diff`, show disposition
    transition, severity deltas, new/resolved findings, source-risk changes.
  - Coverage: supported attacks, unsupported attacks, honest statistical limitations.

## Part 3: Production Docker Deployment (`Dockerfile`, `.dockerignore`)

- `python:3.12-slim`, CPU-only, system deps `libgl1`, `libglib2.0-0`.
- Install CPU-only PyTorch + project deps from `pyproject.toml`.
- Copy `cv_assure/`, `backend/`, `policies/`, built `frontend/dist/`.
- ENV `CV_ASSURE_PUBLIC_MODE=1`, `CV_ASSURE_MAX_UPLOAD_MB=100`, `EXPOSE 7860`.
- Entrypoint `uvicorn backend.main:app --host 0.0.0.0 --port 7860`.
- `.dockerignore`: `frontend/node_modules/`, `demo_run/`, `__pycache__/`, `.pytest_cache/`,
  `.git/`, `*.pyc`.

## Part 4: Automated Verification (`tests/test_online_production.py`)

- `test_empty_boot_and_status`: clean boot, `GET /api/status` → `has_report: False`.
- `test_full_upload_scan_pipeline`: zipped synthetic COCO + model → HTTP 200; populates
  `/api/report`, `/api/findings`, `/api/sources`.
- `test_upload_rejects_zip_slip`: `../evil.txt` member → HTTP 400.
- `test_remediate_endpoint_returns_clean_zip`: after scan, `POST /api/remediate` → 200,
  `application/zip` containing `remediation_manifest.json` and cleaned annotations.
- `test_diff_endpoint_compares_reports`: `POST /api/diff` with a baseline → 200 with
  `disposition_transition`, `regressed`, `severity_delta`.

## Done Criteria

```bash
cd frontend && npm run build
cd ..
python -m pytest -q
python redteam\run_benchmark.py --seed 0
```
