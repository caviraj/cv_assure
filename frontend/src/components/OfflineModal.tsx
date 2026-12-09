import { useState } from "react";
import { CheckIcon, CloseIcon, CopyIcon, TerminalIcon } from "./Icons";

interface OfflineModalProps {
  onClose: () => void;
}

const DOCKER_CMD = `docker build -t cv-assure .
docker run --rm -p 127.0.0.1:7860:7860 -e CV_ASSURE_PUBLIC_MODE=1 cv-assure`;

const CLI_CMD = `python -m pip install --no-index --find-links ./wheelhouse -e .
cv-assure scan \\
  --dataset path/to/ann.json --format coco \\
  --metadata path/to/metadata.csv \\
  --model path/to/model.pt \\
  --policy policies/default_strict.yaml \\
  --html-out dossier.html --sarif-out report.sarif \\
  --out report.json
cv-assure serve --report report.json --port 8011`;

function CopyableCommand({ label, command }: { label: string; command: string }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      /* clipboard permission denied */
    }
  }

  return (
    <div className="code-block">
      <div className="code-head">
        <span>{label}</span>
        <button type="button" className="btn btn-sm" onClick={handleCopy}>
          {copied ? <CheckIcon /> : <CopyIcon />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="code-pre">{command}</pre>
    </div>
  );
}

export function OfflineModal({ onClose }: OfflineModalProps) {
  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Run Offline Air-Gapped Deployment"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            marginBottom: "12px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <TerminalIcon />
            <h2 style={{ margin: 0, fontSize: "16px", fontWeight: 600 }}>
              Run Offline (Air-Gapped Deployment)
            </h2>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close">
            <CloseIcon />
            Close
          </button>
        </div>

        <p style={{ margin: "0 0 14px", color: "var(--text-secondary)", fontSize: "13px" }}>
          The exact same assurance engine executes 100% locally on CPU-only workstations or
          air-gapped CI/CD runners with zero outbound network requests, zero CDN assets, and a
          vendored 3.7 MB MobileNetV3 feature extractor.
        </p>

        <CopyableCommand label="Air-Gapped Python CLI (Loopback Dashboard)" command={CLI_CMD} />
        <CopyableCommand label="Self-Hosted Docker Container" command={DOCKER_CMD} />

        <div className="alert-info" style={{ marginBottom: 0 }}>
          <strong>Verification &amp; Remediation Commands:</strong> Run{" "}
          <span className="mono">cv-assure verify-logs --logs audit.jsonl --pubkey keys/ed25519.pub</span>{" "}
          to validate the hash chain, or{" "}
          <span className="mono">cv-assure remediate --dataset ann.json --report report.json --out clean/</span>{" "}
          for atomic clean dataset export.
        </div>
      </div>
    </div>
  );
}
