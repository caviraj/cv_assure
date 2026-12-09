# Product Requirements Document (PRD): Offline Computer Vision Security & Assurance Framework

**Document Version:** 1.0

**Date:** December 5, 2026

**Author Role:** Senior AI Security Engineer

**Target Architecture:** Approach A — Modular Python Core Engine + Headless CLI + Local FastAPI/React Analyst Dashboard

**Security Framework Alignment:** OWASP Machine Learning Security Top 10, MITRE ATLAS, NIST AI RMF (Govern, Map, Measure, Manage)

## 1. Executive Summary & Problem Statement

Operational computer vision (CV) pipelines routinely aggregate training datasets from multiple untrusted or semi-trusted contributors, rely on pretrained or vendor-supplied models, and emit inference records consumed by downstream decision systems. This multi-party supply chain introduces severe integrity risks across three lifecycle stages:

1. **Training Data:** Poisoning via trigger injection, label flipping, systematic mislabelling, near-duplicate flooding, and out-of-distribution (OOD) insertion.

2. **Trained Models:** Weight tampering, silent model substitution, or embedded backdoors invisible to standard validation accuracy metrics.

3. **Inference Outputs:** Post-hoc alteration, record substitution, or replay attacks when outputs are not cryptographically bound to the exact input, model, and preprocessing chain.

Existing open-source tools address only isolated slices of this lifecycle and frequently assume cloud connectivity or white-box access. This product delivers a **unified, 100% offline, model-agnostic assurance layer** that evaluates datasets, models, and inference records without assuming any contributing source is trusted, producing tamper-evident, analyst-ready risk assessments.

## 2. Goals, Non-Goals & Strict Constraints

### 2.1 Primary Goals

* **Unified Lifecycle Assurance:** Evaluate training data, model behavior/weights, inference provenance, and distribution shift within a single extensible framework.

* **Source-Level Attribution:** Aggregate sample-level anomalies into contributor/batch/source-level risk scores rather than flagging samples in isolation.

* **Actionable Governance:** Every finding must include a human-readable explanation, quantitative evidence, severity/confidence, affected asset, and recommended disposition (`ACCEPT`, `REVIEW`, or `QUARANTINE`).

* **Reproducible Red-Team Validation:** Include an offline attack simulator to deterministically inject representative threats and benchmark detection performance.

### 2.2 Non-Goals

* Traditional network/OS cybersecurity controls (firewalls, endpoint EDR, IAM).

* Automated model retraining or active defense remediation in the baseline evaluation workflow (optional remediation hooks may be added later, but baseline assurance must not require retraining).

* Cloud-hosted SaaS telemetry, external API calls, or online license/model-registry lookups.

### 2.3 Hard Operational Constraints

| Constraint | Requirement | 
| ----- | ----- | 
| **Air-Gapped Execution** | 100% offline operation. Zero outbound network calls, cloud APIs, or external weight downloads at runtime. | 
| **Format Agnosticism** | Native ingestion for **COCO** (`.json`) and **YOLO** (`.txt` + `data.yaml`) datasets; **PyTorch / TorchScript** (`.pt`, `.pth`) and **ONNX** (`.onnx`) models. | 
| **No Baseline Retraining** | All integrity assessments must execute without retraining the supplied model. | 
| **Graceful Access Fallback** | White-box checks must degrade gracefully and explicitly report `UNAVAILABLE (black-box mode)` when only inference-only access is provided. | 

## 3. Threat Model & Attack Surface

The framework assumes a zero-trust supply chain where data contributors, model vendors, or downstream storage operators may be compromised or negligent.

| Lifecycle Stage | Threat Class | Representative Attack / Failure Mode | 
| ----- | ----- | ----- | 
| **Data** | Trigger Injection | BadNets-style localized pixel/patch triggers embedded in a subset of images. | 
| **Data** | Label Manipulation | Random label flipping or targeted systematic mislabelling by a specific contributor. | 
| **Data** | Dataset Flooding | Near-duplicate image flooding to bias class weights or dilute validation splits. | 
| **Data** | OOD Insertion | Unrelated or corrupted imagery injected into training batches. | 
| **Model** | Model Substitution | Swapping an approved model artifact with an unverified or degraded binary. | 
| **Model** | Backdoor / Trojan | Hidden trigger-to-target-class mapping dormant on clean validation sets. | 
| **Inference** | Output Tampering | Modifying predicted classes, bounding boxes, or confidence scores post-inference. | 
| **Inference** | Replay / Substitution | Re-submitting valid historical inference records for new inputs or skipping records. | 
| **Operational** | Shift vs. Manipulation | Distinguishing benign environmental drift (lighting, season, sensor) from targeted adversarial manipulation. | 

## 4. System Architecture (Approach A)

The system is structured into three decoupled layers running locally on a single air-gapped workstation:

1. **Modular Python Core Engine (`cv_assure/`):**

   * **Adapters Layer:** Normalizes COCO/YOLO datasets into `SampleRecord` objects and wraps PyTorch/ONNX models behind a unified `ModelWrapper` interface (`white_box` vs. `black_box`).

   * **Five Assurance Modules:** Independent, pluggable scanners for Data Integrity, Model Integrity, Inference Provenance, Distribution Shift, and Governance/Audit.

   * **Local Reference Assets:** Pre-bundled lightweight ONNX feature extractor (e.g., MobileNetV3 / ResNet18) and Ed25519 local signing keys.

2. **Headless CLI (`cv-assure`):**

   * Enables automated, scriptable offline scans (`cv-assure scan --dataset ... --model ... --logs ...`).

   * Emits structured JSON assurance reports, hash-chained audit logs, and deterministic CI/CD exit codes (`0` = Accept, `1` = Review, `2` = Quarantine).

3. **Local Analyst Dashboard (FastAPI + React/TypeScript/Tailwind):**

   * FastAPI backend binds strictly to `127.0.0.1` and serves scan artifacts, visual evidence (flagged images, bounding boxes, heatmaps), and cryptographic verification status.

   * React frontend allows analysts to filter findings by severity/source, inspect evidence, and record final dispositions into the tamper-evident audit log.

## 5. Functional Requirements

### FR-1: Model & Dataset Abstraction Layer

* **FR-1.1:** Parse COCO JSON and YOLO directory structures (including optional `metadata.csv` mapping `image_id` to `contributor_id`, `batch_id`, and `source_id`).

* **FR-1.2:** Load PyTorch (`.pt`/`.pth`), TorchScript, and ONNX (`.onnx` via `onnxruntime`) models.

* **FR-1.3:** Automatically detect and declare `access_level` (`white_box` when weights/intermediate activations are accessible; `black_box` when only input-output inference is exposed).

### FR-2: Training-Data Integrity Module

* **FR-2.1 (Near-Duplicate Flooding):** Detect exact and near-duplicate images using perceptual hashing (`pHash`/`dHash`) combined with cosine similarity on local backbone embeddings.

* **FR-2.2 (Label Flipping & Systematic Mislabelling):** Apply Confident Learning (self-confidence and normalized margin analysis) to flag mismatched class labels and anomalous bounding boxes.

* **FR-2.3 (Out-of-Distribution Detection):** Compute Mahalanobis or k-NN distance in embedding space against a declared clean reference split.

* **FR-2.4 (Trigger Injection Detection):** Identify high-frequency localized patch anomalies (spatial variance / FFT analysis) and run Activation Clustering (PCA/ICA + K-Means on penultimate activations per class) to isolate poisoned sub-clusters.

* **FR-2.5 (Source-Level Risk Aggregation):** Aggregate sample-level flags by `contributor_id`, `batch_id`, or `source_id` to compute a weighted Source Risk Score reflecting flag density, severity, and systematic bias.

### FR-3: Model Integrity Module

* **FR-3.1 (Artifact & Substitution Check):** Compute SHA-256 digests of model files/weights and compare against a declared reference manifest.

* **FR-3.2 (White-Box Assessment):** When `white_box` access is available, compute parameter/activation statistics (L2 norms, kurtosis, hyper-active neurons) and execute lightweight trigger reconstruction (mask + pattern optimization with MAD outlier scoring).

* **FR-3.3 (Black-Box Assessment & Fallback):** When `black_box` access is detected, log white-box checks as `UNAVAILABLE` without failing, and execute:

  * **Behavioural Fingerprinting:** Evaluate a deterministic Reference Battery and compare output logit/prediction distributions (KL divergence / agreement rate) against a baseline.

  * **Perturbation Entropy Analysis (STRIP-style):** Superimpose clean reference images onto test inputs and flag abnormally low prediction entropy indicative of backdoor triggers.

* **FR-3.4 (Transparency):** Output explicit access assumptions, confidence scores, and method limitations in the assessment block.

### FR-4: Inference Provenance & Output Integrity Module

* **FR-4.1 (Cryptographic Binding):** Generate a canonical JSON envelope binding:

  * `input_sha256` (raw input image bytes)

  * `model_sha256` (model weight/file digest)

  * `config_sha256` (preprocessing transforms, resize/normalization, inference thresholds)

  * `output_payload` (predictions, bounding boxes, confidences)

* **FR-4.2 (Anti-Replay & Ordering Controls):** Include monotonic `sequence_id`, `utc_timestamp`, cryptographic `nonce`, and `prev_record_hash` (hash-chaining).

* **FR-4.3 (Signing & Verification):** Sign each canonical envelope using a local **Ed25519** private key. Provide an offline verifier that detects post-hoc edits, model swaps, deleted records, or replayed outputs.

### FR-5: Distribution-Shift & Anomaly Assessment Module

* **FR-5.1 (Acquisition & Image Metrics):** Extract brightness/illumination histograms (HSV), blur (Laplacian variance), contrast, and sensor noise profiles.

* **FR-5.2 (Feature-Level Shift):** Measure embedding distribution divergence (Maximum Mean Discrepancy / Fréchet Distance) against the reference distribution.

* **FR-5.3 (Operational Drift vs. Suspicious Manipulation):** Classify observed shifts using heuristic and statistical evidence:

  * *Probable Operational Drift:* Global, smooth image-level shifts (e.g., low illumination, seasonal color shift) with gradual confidence decay.

  * *Suspicious Manipulation:* Localized high-frequency artifacts, abrupt class-specific flips, or anomalies concentrated in a single source/batch.

* **FR-5.4 (Calibrated Scoring):** Output a calibrated risk/confidence score alongside human-readable shift characterization.

### FR-6: Analyst-Facing Assurance & Governance Module

* **FR-6.1 (Structured Findings):** Every flag must emit `asset_id`, `category`, `severity`, `confidence`, `reason`, `evidence`, and `recommended_disposition` (`ACCEPT`, `REVIEW`, `QUARANTINE`).

* **FR-6.2 (Tamper-Evident Audit Trail):** Record every scan execution, finding summary, and analyst disposition in an append-only, hash-chained `.jsonl` audit log signed with Ed25519.

* **FR-6.3 (Coverage Statement):** Automatically embed a machine- and human-readable `coverage_and_limitations` section in every assurance report.

## 6. Non-Functional Requirements

* **Offline & Air-Gapped Purity:** All Python dependencies, frontend bundles, and reference backbones must be installable from a local wheelhouse/archive with zero internet access.

* **Resource Efficiency:** Must execute reliably on standard CPU-only local workstations (minimum 8 GB RAM) via streaming batch processing, configurable batch sizes, and memory-mapped image loading, with automatic GPU acceleration when CUDA is present.

* **Determinism & Reproducibility:** Fixed random seeds across clustering, perturbation, and red-team injection routines so repeated runs on identical inputs yield identical reports.

* **Security of the Tool Itself:** FastAPI server must bind strictly to `localhost` (`127.0.0.1`), validate all file paths against directory traversal, and load PyTorch checkpoints safely (`weights_only=True` where supported, or isolated ONNX runtime).

## 7. Data Schemas & Contracts

### 7.1 Assurance Report Schema (`assurance_report.json`)

```
{
  "report_id": "uuid-v4",
  "generated_at_utc": "2026-12-05T09:15:00Z",
  "overall_disposition": "QUARANTINE",
  "access_mode": "white_box",
  "summary": {
    "total_assets_scanned": 1200,
    "high_severity_flags": 14,
    "risky_sources": ["contrib_07"]
  },
  "findings": [
    {
      "asset_id": "batch_04/img_0102.jpg",
      "category": "training_data.trigger_injection",
      "severity": "HIGH",
      "confidence": 0.91,
      "reason": "Localized 16x16 high-frequency patch in bottom-right corner; forms isolated activation cluster.",
      "evidence": {
        "cluster_silhouette": 0.78,
        "fft_anomaly_score": 4.2,
        "source_id": "contrib_07"
      },
      "recommended_disposition": "QUARANTINE"
    }
  ],
  "source_risk_assessments": [
    {
      "source_id": "contrib_07",
      "sample_count": 150,
      "flagged_ratio": 0.24,
      "risk_score": 0.88,
      "recommended_disposition": "QUARANTINE"
    }
  ],
  "coverage_and_limitations": {
    "supported_attacks": [
      "BadNets localized patch triggers",
      "Random and systematic label flipping",
      "Near-duplicate dataset flooding",
      "Out-of-distribution sample insertion",
      "Model artifact substitution",
      "Inference record tampering and replay"
    ],
    "unsupported_or_limited": [
      "Stealthy clean-label semantic backdoors under black-box-only access",
      "Adaptive adversaries with full knowledge of detection thresholds"
    ]
  }
}

```

### 7.2 Cryptographic Inference Envelope (`inference_record.json`)

```
{
  "sequence_id": 42,
  "utc_timestamp": "2026-12-05T09:14:58Z",
  "nonce": "9f86d081884c7d65",
  "input_sha256": "e3b0c44298fc1c149afbf4c8996fb924...",
  "model_sha256": "8f434346648f6b96df89dda901c5176b...",
  "config_sha256": "2c26b46b68ffc68ff99b453c1d304134...",
  "output_payload": {
    "predictions": [{"class": "person", "score": 0.96, "bbox": [120, 45, 310, 410]}]
  },
  "prev_record_hash": "a1b2c3d4...",
  "signature_ed25519": "base64-encoded-signature"
}

```

## 8. Verification, Validation & Red-Team Testbed

To prove end-to-end effectiveness without relying on external services, the repository shall include a reproducible `redteam/` evaluation suite:

1. **Baseline Clean Assets:** Publicly available CV dataset subset (e.g., COCO/YOLO formatted subset or CIFAR-10/VOC) + clean PyTorch/ONNX model.

2. **Deterministic Threat Injectors:**

   * `inject_trigger.py`: Stamps configurable patch triggers onto 5–10% of a target contributor's images.

   * `inject_label_flip.py`: Flips 10% of labels systematically from Class A to Class B.

   * `inject_duplicates_ood.py`: Adds near-duplicate augmented copies and OOD images.

   * `inject_model_swap.py`: Substitutes model weights or injects a backdoored checkpoint.

   * `inject_log_tamper.py`: Alters a prediction confidence score, deletes a record, and replays an older record.

3. **Success Metrics:**

   * **Detection Recall / Precision:** $\ge 85\%$ recall on injected triggers, label flips, and duplicates; $100\%$ detection rate on cryptographic provenance tampering and replay.

   * **Fallback Verification:** Automated test confirming zero crashes and accurate `UNAVAILABLE` reporting in black-box mode.

## 9. Coverage Statement & Known Limitations

* **Supported:** Localized visual triggers, label flipping, near-duplicate flooding, OOD insertion, model file substitution, backdoor behavioral anomalies, operational vs. manipulated shift heuristics, and cryptographic inference tampering/replay.

* **Known Limitations:**

  * Black-box mode cannot inspect internal weights or reconstruct pixel-level triggers directly; detection relies on behavioral fingerprinting and perturbation entropy.

  * Highly stealthy, natural/semantic backdoors (e.g., wearing a specific real-world accessory) may evade patch-based and statistical detectors without domain-specific reference batteries.

  * Source-level risk aggregation requires contributor/batch metadata; when absent, the system falls back to sample-level reporting only.

## 10. Deliverables & Phased Roadmap

| Phase | Milestone | Key Deliverables | 
| ----- | ----- | ----- | 
| **Phase 1** | Core Adapters & Provenance | COCO/YOLO parsers, PyTorch/ONNX wrappers, Ed25519 inference provenance signer/verifier, hash-chained audit log. | 
| **Phase 2** | Data & Shift Scanners | Duplicate/OOD/Label-flip/Trigger detectors, source-level risk aggregator, operational drift vs. manipulation classifier. | 
| **Phase 3** | Model Integrity & Fallback | White-box weight/activation/trigger checks + black-box fingerprinting & STRIP fallback. | 
| **Phase 4** | CLI, Dashboard & Red-Team | `cv-assure` CLI, local FastAPI + React/Tailwind Analyst Dashboard, reproducible `redteam/` testbed, final documentation & coverage statement. | 
