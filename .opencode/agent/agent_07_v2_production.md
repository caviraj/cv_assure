# Subagent 7: v2.0 Production-Grade Assurance & Governance Upgrade

## Role

You are a Principal AI Security & MLOps Engineer upgrading the verified cv-assure v0.1.0
codebase (28/28 pytest passing, 100% offline, CPU-only, Python 3.14) into a production-grade,
enterprise/defense-ready offline assurance system.

## Hard Constraints (Non-Negotiable)

- **100% Offline & Air-Gapped:** Zero outbound network calls, zero external CDNs, zero runtime
  model downloads.
- **Environment Compatibility:** Do not introduce unavailable packages (`imagehash`, `pynacl`,
  `hatchling`). Stick strictly to already-installed dependencies (`pydantic`, `numpy`,
  `opencv-python-headless`, `onnxruntime`, `torch`, `scikit-learn`, `Pillow`, `cryptography`,
  `fastapi`, `typer`, `pyyaml`).
- **CPU-Only & Low RAM (8 GB):** Keep `batch_size <= 16`, use streaming/capped memory, and
  avoid full-dataset in-RAM copies.
- **Zero Regressions:** All 28 existing tests in `tests/` and
  `python redteam/run_benchmark.py --seed 0` (100% recall across all 5 attacks) must continue
  to pass without breaking existing CLI flags or PRD §7.1 / §7.2 schemas.

## File Ownership & Scope

### New Files to Create

- `cv_assure/modules/policy.py` — Declarative Policy-as-Code engine + waiver support
- `cv_assure/modules/remediation.py` — Atomic quarantine & clean COCO/YOLO dataset exporter
- `cv_assure/modules/exporters.py` — Self-contained offline HTML Dossier + SARIF 2.1.0 exporter
- `cv_assure/modules/diff.py` — Multi-run assurance diff & regression gatekeeper
- `policies/default_strict.yaml` — Reference production policy pack
- `tests/test_v2_production.py` — Comprehensive pytest suite for all v2.0 features

### Existing Files to Extend (Backward-Compatible Only)

- `cv_assure/modules/data_integrity.py` — Add Spectral Signatures (SVD) white-box detector +
  black-box fallback
- `cv_assure/modules/governance.py` — Integrate policy evaluation into `AssuranceReportBuilder`
  and update `CoverageStatement`
- `cv_assure/cli.py` — Add `remediate`, `diff`, `validate-policy` commands, plus `--policy`,
  `--html-out`, `--sarif-out` flags on `scan`
- `backend/routes.py` — Add `GET /api/export/html` and `GET /api/export/sarif` endpoints

## Production Feature Specifications

### 1. Policy-as-Code Gatekeeper (`cv_assure/modules/policy.py`)

Hardcoded severity-to-disposition rules are insufficient for production deployments.
Implement a declarative YAML/JSON policy engine:

**Schema (`PolicyConfig` in `policy.py`):**

- `policy_id: str`, `version: str`
- `max_critical: int = 0`, `max_high: int = 0`, `max_medium: int = 5`
- `max_source_risk_score: float = 50.0`
- `blocked_categories: list[str]` (any finding in these categories forces QUARANTINE)
- `required_modules: list[str]` (if any required module has status in `("error", "unavailable")`,
  escalate to REVIEW or QUARANTINE per `fail_closed: bool = True`)
- `waivers: list[PolicyWaiver]` (`asset_id`, `category`, `reason`, `approved_by`,
  `expires_at_utc`). Expired waivers must be ignored and flagged as MEDIUM
  (`policy.waiver_expired`).

**Evaluation:** `evaluate_policy(report: AssuranceReport, policy: PolicyConfig) ->
PolicyEvaluationResult` returning final disposition, `violations: list[str]`,
`applied_waivers: list[str]`, and `policy_sha256`.

**Default Policy (`policies/default_strict.yaml`):** Ship a clean, well-documented production
policy pack.

**CLI:**

- `cv-assure scan ... --policy policies/default_strict.yaml`
- `cv-assure validate-policy --policy <path>` (validates schema and checks for expired waivers;
  exits 0 or 2).

### 2. Atomic Cryptographic Remediation (`cv_assure/modules/remediation.py`)

Enable safe, auditable dataset sanitization without mutating the original dataset:

**Function:** `export_clean_dataset(dataset: LoadedDataset, report: AssuranceReport,
out_dir: Path, exclude_dispositions=("QUARANTINE",), exclude_sources: list[str] | None = None,
link_mode: Literal["copy", "hardlink"] = "copy", private_key=None) -> dict`

**Behavior:**

- Write to a temporary staging directory and atomically rename/move on completion.
- Exclude all assets matching `exclude_dispositions` or belonging to `exclude_sources`.
- Rewrite valid, re-indexed COCO (`ann.json`) or YOLO (`data.yaml` + `.txt` labels) annotations
  and filtered `metadata.csv`.
- Emit `remediation_manifest.json` containing: `source_report_id`, `policy_sha256`,
  `original_count`, `clean_count`, `removed_asset_ids`, `removed_sources`,
  `clean_dataset_sha256`, `utc_timestamp`, and Ed25519 signature (if `private_key` provided).
- Append a remediation event to `AuditLogger` if an audit log path is configured.

**CLI:** `cv-assure remediate --dataset <path> --format <coco|yolo> --report <report.json>
--out <clean_dir> [--exclude-source <id>] [--hardlink] [--key <pem>]`

### 3. Spectral Signatures Poisoning Detector (`cv_assure/modules/data_integrity.py`)

Upgrade white-box poisoning detection to catch stealthy triggers that evade spatial
high-frequency checks:

**Implementation:**

- Add `_detect_spectral_signatures(embeddings: np.ndarray, labels: list[int],
  sample_ids: list[str], mad_threshold: float = 3.5) -> list[Finding]`.
- For each class with $\ge 8$ samples: center the penultimate embeddings
  $M = R - \bar{R}$, compute the top right singular vector $v_1$ via SVD
  (`np.linalg.svd(..., full_matrices=False)`), and score each sample $i$ by outlier
  correlation $\tau_i = ((R_i - \bar{R}) \cdot v_1)^2$.
- Flag samples exceeding `median + mad_threshold * MAD` (with a minimum variance guard so
  clean uniform classes do not false-positive).
- Emit `Finding` with `category="trigger_spectral_signature"`, `severity="HIGH"`,
  `recommended_disposition="QUARANTINE"`, and
  `evidence={"spectral_score": ..., "mad_z": ..., "class_id": ...}`.
- **Fallback:** In `black_box` mode, explicitly record `trigger_spectral_signature` in
  `checks_unavailable` without raising.
- **Governance:** Add "Spectral Signatures (SVD embedding outlier detection)" to
  `CoverageStatement.supported_attacks`.

### 4. Multi-Run Assurance Diff & Regression Gate (`cv_assure/modules/diff.py`)

Support continuous air-gapped MLOps by comparing a baseline scan against a new scan:

**Function:** `diff_reports(baseline: AssuranceReport, current: AssuranceReport) -> dict`

**Outputs:**

- `disposition_transition`: e.g., `"ACCEPT -> QUARANTINE"`, `regressed: bool`
- `severity_delta`: per-severity count changes (CRITICAL, HIGH, MEDIUM, LOW)
- `new_findings`: findings present in current but not baseline (keyed by
  `(asset_id, category)`)
- `resolved_findings`: findings present in baseline but not current
- `source_risk_deltas`: per-source risk score change (`baseline_score`, `current_score`,
  `delta`)

**CLI:** `cv-assure diff --baseline <r1.json> --current <r2.json> [--out diff.json]`

**Exit codes:** `2` if regressed to QUARANTINE or new CRITICAL findings appeared; `1` if
regressed to REVIEW or new HIGH/MEDIUM findings appeared; `0` otherwise.

### 5. Offline HTML Executive Dossier & SARIF 2.1.0 Exporter (`cv_assure/modules/exporters.py`)

Provide both human-readable executive sign-off and machine-readable CI/CD security
integration:

**HTML Dossier (`render_html_report(report: AssuranceReport, dataset: LoadedDataset | None =
None) -> str`):**

- 100% self-contained single HTML file (inlined CSS, zero `http://`/`https://` external links,
  `@media print` stylesheet for clean PDF printing).
- Sections: Verdict Seal & Report Signature Status, Policy Evaluation Summary, Severity
  Counts, Module Health Table, Ranked Source Risk Table, Findings Table with embedded base64
  PNG thumbnails/trigger heatmaps (capped to top 20 CRITICAL/HIGH findings to keep file size
  small), Audit Chain Status, and explicit Coverage & Limitations Statement.

**SARIF 2.1.0 (`render_sarif_report(report: AssuranceReport) -> dict`):**

- Valid SARIF 2.1.0 JSON mapping cv-assure modules/categories to
  `runs[0].tool.driver.rules` and findings to `runs[0].results`
  (CRITICAL/HIGH $\rightarrow$ error, MEDIUM $\rightarrow$ warning, LOW $\rightarrow$ note).

**CLI & Backend:**

- Add `--html-out <path>` and `--sarif-out <path>` to `cv-assure scan`.
- Add `GET /api/export/html` (`text/html`) and `GET /api/export/sarif`
  (`application/sarif+json`) to `backend/routes.py`.

## Automated Verification (`tests/test_v2_production.py`)

Write deterministic, offline pytest tests verifying:

- `test_policy_engine_blocks_and_waivers`: verifies `blocked_categories` forces QUARANTINE,
  active waivers suppress findings, and expired waivers emit `policy.waiver_expired`.
- `test_remediate_coco_and_yolo_clean_export`: verifies quarantined assets are excluded from
  exported COCO/YOLO datasets, annotations remain valid, and `remediation_manifest.json` is
  signed and accurate.
- `test_spectral_signatures_whitebox_and_blackbox`: verifies SVD catches an injected
  embedding-space outlier in `white_box` mode and cleanly reports unavailable in `black_box`
  mode.
- `test_diff_detects_regression_and_exit_codes`: verifies `diff_reports()` and `cv-assure diff`
  detect newly injected threats and return exit code 2.
- `test_html_dossier_offline_and_sarif_schema`: asserts HTML output has zero external
  `http://`/`https://` URLs, contains verdict + coverage blocks, and SARIF output conforms to
  `version == "2.1.0"` with valid `runs[0].results`.
- `test_backend_export_endpoints`: verifies `GET /api/export/html` and `GET /api/export/sarif`
  return HTTP 200 with expected content types.

## Done Criteria

Run and verify all three commands pass with zero errors:

```bash
python -m pytest -q
python redteam\run_benchmark.py --seed 0
python -m cv_assure.cli validate-policy --policy policies\default_strict.yaml
```
