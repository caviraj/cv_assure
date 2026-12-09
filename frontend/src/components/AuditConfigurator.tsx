import { useRef, useState } from "react";
import { postScan } from "../api";
import type { PlatformStatus, Report } from "../types";
import {
  CheckIcon,
  ChevronDownIcon,
  CopyIcon,
  ShieldIcon,
  SlidersIcon,
  TerminalIcon,
  UploadIcon,
} from "./Icons";

interface AuditConfiguratorProps {
  status: PlatformStatus | null;
  onScanComplete: (report: Report) => void;
  onOpenOffline: () => void;
}

const QUICK_DOCKER = `docker run --rm -p 127.0.0.1:7860:7860 -e CV_ASSURE_PUBLIC_MODE=1 cv-assure`;
const QUICK_CLI = `cv-assure scan --dataset ann.json --format coco --model model.pt --policy policies/default_strict.yaml --out report.json`;

const CAPABILITIES = [
  {
    title: "Data Integrity",
    desc: "Perceptual/FFT duplicate flooding, Confident-Learning label flips, geometry checks, and kNN out-of-distribution scoring.",
  },
  {
    title: "Backdoor & Spectral SVD",
    desc: "Spatial high-frequency trigger detection, PCA/ICA activation clustering, and per-class SVD spectral signature outlier screening.",
  },
  {
    title: "Model Integrity",
    desc: "SHA-256 weight verification, parameter statistics, Neural-Cleanse trigger reconstruction, behavioral fingerprinting, and STRIP.",
  },
  {
    title: "Distribution Shift",
    desc: "Separates benign operational drift (lighting, sensor, weather) from localized edits or poisoned contributor batches.",
  },
  {
    title: "Cryptographic Provenance",
    desc: "Ed25519-signed assurance reports and hash-chained .jsonl audit trails with head anchors against truncation or replay.",
  },
  {
    title: "Policy & Remediation",
    desc: "Declarative YAML policy gates, time-boxed waivers, SARIF 2.1.0 & HTML dossiers, and atomic re-indexed clean dataset export.",
  },
];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AuditConfigurator({
  status,
  onScanComplete,
  onOpenOffline,
}: AuditConfiguratorProps) {
  const [datasetZip, setDatasetZip] = useState<File | null>(null);
  const [format, setFormat] = useState<"coco" | "yolo">("coco");
  const [modelFile, setModelFile] = useState<File | null>(null);
  const [modelSha256, setModelSha256] = useState("");
  const [blackBox, setBlackBox] = useState(false);

  const [showAdvanced, setShowAdvanced] = useState(false);
  const [metadataCsv, setMetadataCsv] = useState<File | null>(null);
  const [referenceZip, setReferenceZip] = useState<File | null>(null);
  const [policyFile, setPolicyFile] = useState<File | null>(null);
  const [seed, setSeed] = useState("0");

  const [dragging, setDragging] = useState(false);
  const [running, setRunning] = useState(false);
  const [stageText, setStageText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const datasetInputRef = useRef<HTMLInputElement>(null);
  const modelInputRef = useRef<HTMLInputElement>(null);
  const metaInputRef = useRef<HTMLInputElement>(null);
  const refInputRef = useRef<HTMLInputElement>(null);
  const policyInputRef = useRef<HTMLInputElement>(null);

  async function copySnippet(key: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      /* ignore */
    }
  }

  async function handleRun(event: React.FormEvent) {
    event.preventDefault();
    if (!datasetZip) {
      setError("Select a COCO or YOLO dataset archive (.zip) before running the audit.");
      return;
    }

    setError(null);
    setRunning(true);
    setStageText("Uploading archive and executing assurance modules...");

    try {
      const form = new FormData();
      form.append("dataset_zip", datasetZip);
      form.append("format", format);
      if (modelFile) form.append("model_file", modelFile);
      if (modelSha256.trim()) form.append("model_sha256", modelSha256.trim());
      form.append("black_box", String(blackBox));
      if (metadataCsv) form.append("metadata_csv", metadataCsv);
      if (referenceZip) form.append("reference_zip", referenceZip);
      if (policyFile) form.append("policy_file", policyFile);
      form.append("seed", String(Number.parseInt(seed, 10) || 0));

      const report = await postScan(form);
      onScanComplete(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
      setStageText("");
    }
  }

  const maxMb = status?.max_upload_mb ?? 100;

  return (
    <div className="page-shell">
      <header className="hero-header">
        <h1>Computer Vision Security &amp; Assurance Engine</h1>
        <p>
          Audit training datasets, model weights, distribution shift, and cryptographic provenance
          with policy-gated quarantine and atomic dataset sanitization.
        </p>
      </header>

      <div className="config-grid">
        <form className="panel" onSubmit={handleRun}>
          <h2 className="panel-title">Configure &amp; Run Audit</h2>
          <p className="panel-sub">
            Upload a dataset archive (max {maxMb} MB, up to 500 files) and optional model artifact
            to execute the full assurance pipeline.
          </p>

          {error && <div className="alert-error">{error}</div>}

          <div className="field-group">
            <div className="field-label-row">
              <span className="field-label">Dataset Archive (.zip)</span>
              <div className="segmented" role="group" aria-label="Dataset format">
                <button
                  type="button"
                  className={format === "coco" ? "active" : ""}
                  onClick={() => setFormat("coco")}
                >
                  COCO
                </button>
                <button
                  type="button"
                  className={format === "yolo" ? "active" : ""}
                  onClick={() => setFormat("yolo")}
                >
                  YOLO
                </button>
              </div>
            </div>

            <input
              ref={datasetInputRef}
              type="file"
              accept=".zip,application/zip"
              style={{ display: "none" }}
              onChange={(e) => {
                const file = e.target.files?.[0] ?? null;
                setDatasetZip(file);
                setError(null);
              }}
            />

            <div
              className={`dropzone${dragging ? " dragging" : ""}`}
              role="button"
              tabIndex={0}
              onClick={() => datasetInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  datasetInputRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                const file = e.dataTransfer.files?.[0] ?? null;
                if (file) {
                  setDatasetZip(file);
                  setError(null);
                }
              }}
            >
              <div className="dropzone-main">
                <UploadIcon />
                {datasetZip ? (
                  <>
                    <span className="dropzone-title mono">{datasetZip.name}</span>
                    <span className="dropzone-hint">
                      {formatBytes(datasetZip.size)} · {format.toUpperCase()} archive selected ·
                      Click to replace
                    </span>
                  </>
                ) : (
                  <>
                    <span className="dropzone-title">
                      Drop {format.toUpperCase()} dataset archive (.zip) or click to browse
                    </span>
                    <span className="dropzone-hint">
                      {format === "coco"
                        ? "Requires ann.json + images (optional metadata.csv)"
                        : "Requires data.yaml + images/ + labels/"}
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="field-group">
            <div className="field-label-row">
              <span className="field-label">Model Artifact (Optional)</span>
              <div className="segmented" role="group" aria-label="Model access level">
                <button
                  type="button"
                  className={!blackBox ? "active" : ""}
                  onClick={() => setBlackBox(false)}
                >
                  White-Box
                </button>
                <button
                  type="button"
                  className={blackBox ? "active" : ""}
                  onClick={() => setBlackBox(true)}
                >
                  Black-Box
                </button>
              </div>
            </div>

            <div className="input-row">
              <div>
                <input
                  ref={modelInputRef}
                  type="file"
                  accept=".onnx,.pt,.pth"
                  style={{ display: "none" }}
                  onChange={(e) => setModelFile(e.target.files?.[0] ?? null)}
                />
                <button
                  type="button"
                  className="file-trigger"
                  onClick={() => modelInputRef.current?.click()}
                >
                  <span className="file-name mono">
                    {modelFile ? modelFile.name : "Select .onnx or .pt model"}
                  </span>
                  <span style={{ color: "var(--text-muted)", fontSize: "12px" }}>
                    {modelFile ? formatBytes(modelFile.size) : "Browse"}
                  </span>
                </button>
              </div>

              <input
                type="text"
                className="text-input mono"
                value={modelSha256}
                onChange={(e) => setModelSha256(e.target.value)}
                placeholder="Expected SHA-256 (optional)"
                aria-label="Expected Model SHA-256"
              />
            </div>
          </div>

          <button
            type="button"
            className="collapse-btn"
            onClick={() => setShowAdvanced((prev) => !prev)}
            aria-expanded={showAdvanced}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: "8px" }}>
              <SlidersIcon />
              Advanced Options (Metadata CSV, Reference Dataset, Policy YAML)
            </span>
            <ChevronDownIcon
              style={{
                transform: showAdvanced ? "rotate(180deg)" : "none",
                transition: "transform 120ms ease",
              }}
            />
          </button>

          {showAdvanced && (
            <div className="advanced-box">
              <div className="input-row">
                <div>
                  <div className="field-label" style={{ marginBottom: "5px" }}>
                    Provenance Metadata (.csv)
                  </div>
                  <input
                    ref={metaInputRef}
                    type="file"
                    accept=".csv,text/csv"
                    style={{ display: "none" }}
                    onChange={(e) => setMetadataCsv(e.target.files?.[0] ?? null)}
                  />
                  <button
                    type="button"
                    className="file-trigger"
                    onClick={() => metaInputRef.current?.click()}
                  >
                    <span className="file-name mono">
                      {metadataCsv ? metadataCsv.name : "Optional metadata.csv"}
                    </span>
                    <span style={{ color: "var(--text-muted)", fontSize: "12px" }}>Browse</span>
                  </button>
                </div>

                <div>
                  <div className="field-label" style={{ marginBottom: "5px" }}>
                    Reference Baseline (.zip)
                  </div>
                  <input
                    ref={refInputRef}
                    type="file"
                    accept=".zip,application/zip"
                    style={{ display: "none" }}
                    onChange={(e) => setReferenceZip(e.target.files?.[0] ?? null)}
                  />
                  <button
                    type="button"
                    className="file-trigger"
                    onClick={() => refInputRef.current?.click()}
                  >
                    <span className="file-name mono">
                      {referenceZip ? referenceZip.name : "Optional reference.zip"}
                    </span>
                    <span style={{ color: "var(--text-muted)", fontSize: "12px" }}>Browse</span>
                  </button>
                </div>
              </div>

              <div className="input-row">
                <div>
                  <div className="field-label" style={{ marginBottom: "5px" }}>
                    Policy Pack (.yaml / .json)
                  </div>
                  <input
                    ref={policyInputRef}
                    type="file"
                    accept=".yaml,.yml,.json"
                    style={{ display: "none" }}
                    onChange={(e) => setPolicyFile(e.target.files?.[0] ?? null)}
                  />
                  <button
                    type="button"
                    className="file-trigger"
                    onClick={() => policyInputRef.current?.click()}
                  >
                    <span className="file-name mono">
                      {policyFile ? policyFile.name : "Default: default_strict.yaml"}
                    </span>
                    <span style={{ color: "var(--text-muted)", fontSize: "12px" }}>Browse</span>
                  </button>
                </div>

                <div>
                  <div className="field-label" style={{ marginBottom: "5px" }}>
                    Deterministic Seed
                  </div>
                  <input
                    type="number"
                    className="text-input mono"
                    value={seed}
                    onChange={(e) => setSeed(e.target.value)}
                    min={0}
                  />
                </div>
              </div>
            </div>
          )}

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "12px",
              flexWrap: "wrap",
            }}
          >
            <button type="submit" className="btn btn-primary" disabled={running || !datasetZip}>
              <ShieldIcon />
              {running ? "Running Audit..." : "Run Full Audit"}
            </button>

            {running && (
              <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                {stageText}
              </span>
            )}
          </div>
        </form>

        <aside className="panel-elevated">
          <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "6px" }}>
            <TerminalIcon />
            <h2 className="panel-title" style={{ margin: 0 }}>
              Strict Privacy? Run 100% Offline
            </h2>
          </div>
          <p className="panel-sub" style={{ marginBottom: "14px" }}>
            Proprietary or restricted computer-vision datasets can be audited on an isolated
            workstation or air-gapped CI runner with zero outbound network calls using the exact
            same engine.
          </p>

          <div className="code-block">
            <div className="code-head">
              <span>Docker Self-Hosted</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => copySnippet("docker", QUICK_DOCKER)}
              >
                {copiedKey === "docker" ? <CheckIcon /> : <CopyIcon />}
                {copiedKey === "docker" ? "Copied" : "Copy"}
              </button>
            </div>
            <pre className="code-pre">{QUICK_DOCKER}</pre>
          </div>

          <div className="code-block">
            <div className="code-head">
              <span>Python CLI (Air-Gapped)</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => copySnippet("cli", QUICK_CLI)}
              >
                {copiedKey === "cli" ? <CheckIcon /> : <CopyIcon />}
                {copiedKey === "cli" ? "Copied" : "Copy"}
              </button>
            </div>
            <pre className="code-pre">{QUICK_CLI}</pre>
          </div>

          <button
            type="button"
            className="btn"
            style={{ width: "100%", marginTop: "4px" }}
            onClick={onOpenOffline}
          >
            View Complete Air-Gapped Instructions
          </button>
        </aside>
      </div>

      <section aria-label="Assurance capabilities" className="capabilities-grid">
        {CAPABILITIES.map((cap) => (
          <div key={cap.title} className="cap-card">
            <h3>{cap.title}</h3>
            <p>{cap.desc}</p>
          </div>
        ))}
      </section>
    </div>
  );
}
