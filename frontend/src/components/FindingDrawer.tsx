import { useEffect, useState } from "react";
import { getOverlay, imageUrl, postDisposition } from "../api";
import type { Disposition, Finding, Overlay } from "../types";
import { CloseIcon } from "./Icons";

interface FindingDrawerProps {
  finding: Finding;
  onClose: () => void;
  onAuditUpdated: () => void;
}

export function FindingDrawer({ finding, onClose, onAuditUpdated }: FindingDrawerProps) {
  const [message, setMessage] = useState<string | null>(null);
  const [overlay, setOverlay] = useState<Overlay | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let live = true;
    setOverlay(null);
    setMessage(null);
    getOverlay(finding.asset_id)
      .then((result) => {
        if (live) setOverlay(result);
      })
      .catch(() => {
        if (live) setOverlay(null);
      });
    return () => {
      live = false;
    };
  }, [finding.asset_id]);

  async function record(disposition: Disposition) {
    setSaving(true);
    try {
      const result = await postDisposition(finding.asset_id, disposition, finding.reason);
      setMessage(`Recorded ${disposition} · audit entry #${result.entry_id}`);
      onAuditUpdated();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Finding evidence detail"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside className="drawer">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            marginBottom: "12px",
          }}
        >
          <span className={`state-tag ${finding.severity}`}>{finding.severity}</span>
          <button type="button" className="btn btn-sm" onClick={onClose}>
            <CloseIcon />
            Close
          </button>
        </div>

        <h2 className="mono" style={{ margin: "0 0 4px", fontSize: "16px" }}>
          {finding.asset_id}
        </h2>
        <p className="mono" style={{ margin: "0 0 10px", fontSize: "12px", color: "var(--text-secondary)" }}>
          {finding.category} · {finding.module} · conf {finding.confidence.toFixed(2)}
        </p>
        <p style={{ margin: "0 0 12px", fontSize: "13px" }}>{finding.reason}</p>

        <div className="visual-frame">
          <img
            className="preview"
            alt={`Sample ${finding.asset_id}`}
            src={imageUrl(finding.asset_id)}
            onError={(event) => {
              (event.currentTarget as HTMLImageElement).style.display = "none";
            }}
          />
          {overlay?.heatmap_png && showHeatmap && (
            <img
              className="heatmap"
              alt="High-frequency evidence heatmap"
              src={`data:image/png;base64,${overlay.heatmap_png}`}
            />
          )}
          {overlay && overlay.bboxes.length > 0 && (
            <svg
              className="boxes"
              viewBox={`0 0 ${overlay.width} ${overlay.height}`}
              preserveAspectRatio="none"
              aria-label="Annotation bounding boxes"
            >
              {overlay.bboxes.map((box, index) => (
                <rect
                  key={`${box.label}:${index}`}
                  x={box.bbox[0] * overlay.width}
                  y={box.bbox[1] * overlay.height}
                  width={(box.bbox[2] - box.bbox[0]) * overlay.width}
                  height={(box.bbox[3] - box.bbox[1]) * overlay.height}
                />
              ))}
            </svg>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "14px" }}>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setShowHeatmap((value) => !value)}
          >
            {showHeatmap ? "Hide Heatmap" : "Show Heatmap"}
          </button>
          <span className="pill mono">{overlay ? overlay.bboxes.length : 0} boxes</span>
          <span className={`state-tag ${finding.recommended_disposition}`}>
            {finding.recommended_disposition}
          </span>
        </div>

        <h3 className="section-heading">Evidence Payload</h3>
        <pre className="evidence-pre">{JSON.stringify(finding.evidence, null, 2)}</pre>

        <h3 className="section-heading">Record Analyst Disposition</h3>
        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
          {(["ACCEPT", "REVIEW", "QUARANTINE"] as const).map((d) => (
            <button
              key={d}
              type="button"
              className="btn btn-sm"
              disabled={saving}
              onClick={() => record(d)}
            >
              Mark {d}
            </button>
          ))}
        </div>
        {message && (
          <p className="mono" style={{ marginTop: "10px", fontSize: "12px", color: "var(--accept)" }}>
            {message}
          </p>
        )}
      </aside>
    </div>
  );
}
