import { useRef, useState } from "react";
import { postScan } from "../api";
import type { PlatformStatus, Report } from "../types";
import {
  ChevronDownIcon,
  FileIcon,
  LockIcon,
  ShieldIcon,
  SlidersIcon,
  UploadIcon,
} from "./Icons";

interface AuditConfiguratorProps {
  status: PlatformStatus | null;
  onScanComplete: (report: Report) => void;
}

const MANIFEST = [
  ["01", "Data integrity", "duplicates · label flips · geometry · OOD"],
  ["02", "Backdoor & spectral", "trigger pixels · activation clustering"],
  ["03", "Model integrity", "SHA-256 · weights · behavioural probes"],
  ["04", "Distribution shift", "drift vs. localized manipulation"],
  ["05", "Policy & provenance", "gate · Ed25519 sign · audit anchor"],
] as const;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AuditConfigurator({ status, onScanComplete }: AuditConfiguratorProps) {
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

  const datasetInputRef = useRef<HTMLInputElement>(null);
  const modelInputRef = useRef<HTMLInputElement>(null);
  const metaInputRef = useRef<HTMLInputElement>(null);
  const refInputRef = useRef<HTMLInputElement>(null);
  const policyInputRef = useRef<HTMLInputElement>(null);

  async function handleRun(event: React.FormEvent) {
    event.preventDefault();
    if (!datasetZip) {
      setError("Select a COCO or YOLO dataset archive (.zip) before running the audit.");
      return;
    }

    setError(null);
    setRunning(true);
    setStageText("Uploading archive and executing assurance modules…");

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
        <span className="mk-eyebrow mono">NEW AUDIT</span>
        <h1>Configure an assurance run</h1>
        <p>
          Upload a dataset archive and optional model artifact. The engine runs all detectors,
          applies your policy, and signs the resulting report before it reaches the console.
        </p>
      </header>

      <div className="config-grid">
        <form className="panel" onSubmit={handleRun}>
          <div className="panel-head">
            <h2 className="panel-title">Inputs</h2>
            <span className="pill mono">
              max {maxMb} MB · 500 files
            </span>
          </div>

          {error && <div className="alert-error">{error}</div>}

          <div className="field-group">
            <div className="field-label-row">
              <span className="field-label">Dataset archive</span>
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
              <span className="field-label">Model artifact (optional)</span>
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
              Advanced options
              <span className="collapse-note">metadata · reference · policy · seed</span>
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
                    Provenance metadata (.csv)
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
                    Reference baseline (.zip)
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
                    Policy pack (.yaml / .json)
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
                    Deterministic seed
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

          <div className="run-row">
            <button type="submit" className="btn btn-primary" disabled={running || !datasetZip}>
              <ShieldIcon />
              {running ? "Running Audit…" : "Run Full Audit"}
            </button>

            {running ? (
              <span className="mono run-stage">
                <span className="run-pulse" />
                {stageText}
              </span>
            ) : (
              <span className="mono run-stage idle">
                Signed report · audit chain anchor · policy verdict
              </span>
            )}
          </div>
        </form>

        <aside className="run-aside">
          <div className="panel-elevated">
            <h2 className="panel-title">Run manifest</h2>
            <p className="panel-sub">
              Every run executes the same deterministic sequence. Stages report degraded coverage
              rather than failing silently.
            </p>

            <ol className="manifest">
              {MANIFEST.map(([n, title, sub]) => (
                <li className="manifest-item" key={n}>
                  <span className="manifest-num mono">{n}</span>
                  <span>
                    <span className="manifest-title">{title}</span>
                    <span className="manifest-sub mono">{sub}</span>
                  </span>
                </li>
              ))}
            </ol>
          </div>

          <div className="panel-elevated aside-note">
            <div className="aside-note-head">
              <LockIcon />
              <span>Handling</span>
            </div>
            <p>
              Uploads are extracted inside a per-session workspace with zip-slip and size guards.
              Reports are signed with Ed25519 and chained into an audit log.
            </p>
            <div className="aside-note-foot mono">
              <FileIcon />
              COCO ann.json · YOLO data.yaml
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
