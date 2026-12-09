import { useMemo, useRef, useState } from "react";
import { postDiff, postRemediate, triggerBlobDownload } from "../api";
import type {
  DiffResult,
  Disposition,
  Finding,
  PolicyEvaluation,
  Report,
} from "../types";
import { FindingDrawer } from "./FindingDrawer";
import { AlertIcon, CheckIcon, DiffIcon, DownloadIcon, UploadIcon } from "./Icons";

type Tab = "summary" | "findings" | "sources" | "remediation" | "diff" | "coverage";

const SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW"] as const;

interface AssuranceConsoleProps {
  report: Report;
  chainOk: boolean | null;
  onRefreshAudit: () => void;
}

function subjectValue(report: Report, group: string, key: string): string {
  const bucket = report.subject?.[group];
  if (bucket && typeof bucket === "object") {
    const value = (bucket as Record<string, unknown>)[key];
    if (value === null || value === undefined || value === "") return "—";
    return String(value);
  }
  return "—";
}

function getPolicyEvaluation(report: Report): PolicyEvaluation | null {
  const raw = report.subject?.policy_evaluation;
  if (raw && typeof raw === "object") {
    return raw as PolicyEvaluation;
  }
  return null;
}

function sourceMatch(finding: Finding, wanted: string): boolean {
  if (wanted === "ALL") return true;
  const value = String(finding.evidence.source_key ?? "");
  if (value === wanted) return true;
  const bare = wanted.split(":").pop() ?? wanted;
  return ["contributor_id", "batch_id", "source_id"].some(
    (key) => String(finding.evidence[key] ?? "") === bare,
  );
}

export function AssuranceConsole({
  report,
  chainOk,
  onRefreshAudit,
}: AssuranceConsoleProps) {
  const [tab, setTab] = useState<Tab>("summary");
  const [selected, setSelected] = useState<Finding | null>(null);
  const [severity, setSeverity] = useState<string>("ALL");
  const [moduleFilter, setModuleFilter] = useState<string>("ALL");
  const [sourceFilter, setSourceFilter] = useState<string>("ALL");

  const modules = useMemo(
    () => Array.from(new Set(report.findings.map((f) => f.module))).sort(),
    [report.findings],
  );
  const sources = useMemo(
    () => Array.from(new Set(report.source_risks.map((risk) => risk.source_key))).sort(),
    [report.source_risks],
  );

  const visibleFindings = useMemo(() => {
    const order = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3 } as const;
    return report.findings
      .filter((f) => severity === "ALL" || f.severity === severity)
      .filter((f) => moduleFilter === "ALL" || f.module === moduleFilter)
      .filter((f) => sourceMatch(f, sourceFilter))
      .slice()
      .sort(
        (a, b) => order[a.severity] - order[b.severity] || a.asset_id.localeCompare(b.asset_id),
      );
  }, [report.findings, severity, moduleFilter, sourceFilter]);

  const highRiskSources = useMemo(
    () => report.source_risks.filter((r) => r.recommended_disposition !== "ACCEPT"),
    [report.source_risks],
  );

  const flaggedAssetCount = useMemo(
    () =>
      new Set(
        report.findings
          .filter((f) => f.recommended_disposition !== "ACCEPT")
          .map((f) => f.asset_id),
      ).size,
    [report.findings],
  );

  const bannerMessage = useMemo(() => {
    if (report.overall_disposition === "QUARANTINE") {
      return `Quarantine recommended: ${flaggedAssetCount} flagged asset(s) and ${highRiskSources.length} elevated-risk source(s) detected. Inspect evidence in Findings or open Remediation to export a sanitized dataset.`;
    }
    if (report.overall_disposition === "REVIEW") {
      return `Manual review required: ${report.findings.length} finding(s) recorded under policy thresholds. Verify flagged assets before promoting this dataset or model.`;
    }
    return "Policy gate passed: no critical or blocking assurance violations detected. Export the signed audit bundle or compare against a baseline in Regression Diff.";
  }, [report.overall_disposition, report.findings.length, flaggedAssetCount, highRiskSources.length]);

  const datasetCount = subjectValue(report, "dataset", "samples");
  const datasetFormat = subjectValue(report, "dataset", "format");
  const modelSha = subjectValue(report, "model", "sha256");

  return (
    <div className="console-layout">
      <aside className="rail">
        <div>
          <div className="rail-section-label">Active Run</div>
          <dl>
            <div>
              <dt>Run ID</dt>
              <dd className="mono">{report.run_id}</dd>
            </div>
            <div>
              <dt>Dataset</dt>
              <dd>
                <span className="mono">{datasetFormat.toUpperCase()}</span> · {datasetCount} samples
              </dd>
            </div>
            <div>
              <dt>Model Artifact</dt>
              <dd className="mono">
                {modelSha === "—" ? "None supplied" : `${modelSha.slice(0, 16)}...`}
              </dd>
            </div>
            <div>
              <dt>Access Mode</dt>
              <dd>{report.access_mode.replace("_", "-")}</dd>
            </div>
            <div>
              <dt>Generated (UTC)</dt>
              <dd className="mono">{report.created_at.slice(0, 19).replace("T", " ")}</dd>
            </div>
            <div>
              <dt>Report Signature</dt>
              <dd className="mono">
                {report.signature
                  ? `Ed25519 · ${report.signature.public_key.slice(0, 12)}...`
                  : "Unsigned"}
              </dd>
            </div>
          </dl>
        </div>

        <div className="chain-box">
          <span className={`dot ${chainOk === null ? "" : chainOk ? "ok" : "bad"}`} />
          <span>
            {chainOk === null
              ? "Audit chain unchecked"
              : chainOk
                ? `Audit chain intact · ${report.audit?.entries ?? 0} entries`
                : "Audit chain verification FAILED"}
          </span>
        </div>
      </aside>

      <main className="console-main">
        <div className={`rec-banner ${report.overall_disposition}`}>
          <div className="rec-banner-text">
            {report.overall_disposition === "ACCEPT" ? (
              <CheckIcon style={{ color: "var(--accept)", flexShrink: 0, marginTop: "2px" }} />
            ) : (
              <AlertIcon
                style={{
                  color:
                    report.overall_disposition === "QUARANTINE"
                      ? "var(--quarantine)"
                      : "var(--review)",
                  flexShrink: 0,
                  marginTop: "2px",
                }}
              />
            )}
            <span>{bannerMessage}</span>
          </div>
          <div style={{ display: "flex", gap: "8px" }}>
            {report.findings.length > 0 && (
              <button type="button" className="btn btn-sm" onClick={() => setTab("findings")}>
                Review Findings
              </button>
            )}
            {report.overall_disposition !== "ACCEPT" && (
              <button type="button" className="btn btn-sm" onClick={() => setTab("remediation")}>
                Open Remediation
              </button>
            )}
          </div>
        </div>

        <nav className="tabs" role="tablist" aria-label="Assurance sections">
          {(
            [
              ["summary", "Summary"],
              ["findings", `Findings (${report.findings.length})`],
              ["sources", `Sources (${report.source_risks.length})`],
              ["remediation", "Remediation"],
              ["diff", "Regression Diff"],
              ["coverage", "Coverage"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={tab === id}
              onClick={() => setTab(id)}
            >
              {label}
            </button>
          ))}
        </nav>

        {tab === "summary" && <SummaryTab report={report} chainOk={chainOk} />}

        {tab === "findings" && (
          <section>
            <div className="filters">
              <label>
                Severity
                <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
                  <option value="ALL">All</option>
                  {SEVERITIES.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                Module
                <select value={moduleFilter} onChange={(e) => setModuleFilter(e.target.value)}>
                  <option value="ALL">All</option>
                  {modules.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                Source
                <select value={sourceFilter} onChange={(e) => setSourceFilter(e.target.value)}>
                  <option value="ALL">All</option>
                  {sources.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>

              <span className="pill mono">{visibleFindings.length} shown</span>
            </div>

            {visibleFindings.length === 0 ? (
              <div className="panel">
                <p style={{ margin: 0, color: "var(--text-secondary)" }}>
                  No findings match the current filter selection.
                </p>
              </div>
            ) : (
              <div className="finding-list">
                {visibleFindings.map((finding, idx) => (
                  <button
                    key={`${finding.module}:${finding.category}:${finding.asset_id}:${idx}`}
                    type="button"
                    className="finding-row"
                    onClick={() => setSelected(finding)}
                  >
                    <span className={`spine ${finding.severity}`} />
                    <span style={{ minWidth: 0 }}>
                      <span className="mono" style={{ fontWeight: 600, display: "block" }}>
                        {finding.asset_id}
                      </span>
                      <span
                        className="mono"
                        style={{ fontSize: "12px", color: "var(--text-secondary)" }}
                      >
                        {finding.category} · {finding.module}
                      </span>
                    </span>
                    <span className={`state-tag ${finding.severity}`}>{finding.severity}</span>
                    <span className="bar" aria-hidden="true">
                      <span style={{ width: `${Math.round(finding.confidence * 100)}%` }} />
                    </span>
                    <span className="mono" style={{ textAlign: "right", color: "var(--text-secondary)" }}>
                      {finding.confidence.toFixed(2)}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </section>
        )}

        {tab === "sources" && <SourcesTab report={report} />}
        {tab === "remediation" && (
          <RemediationTab report={report} onRemediated={onRefreshAudit} />
        )}
        {tab === "diff" && <DiffTab />}
        {tab === "coverage" && <CoverageTab report={report} />}
      </main>

      {selected && (
        <FindingDrawer
          finding={selected}
          onClose={() => setSelected(null)}
          onAuditUpdated={onRefreshAudit}
        />
      )}
    </div>
  );
}

function SummaryTab({ report, chainOk }: { report: Report; chainOk: boolean | null }) {
  const counts = report.severity_counts ?? {};
  const policyEval = getPolicyEvaluation(report);

  return (
    <section>
      <div className="verdict-row">
        <div className={`verdict-badge-lg ${report.overall_disposition}`}>
          <div className="verdict-label">Disposition</div>
          <div className="verdict-value">{report.overall_disposition}</div>
        </div>

        <div className="kpi-grid">
          {SEVERITIES.map((s) => (
            <div key={s} className="kpi-card">
              <div className="kpi-num">{counts[s] ?? 0}</div>
              <div className="kpi-label">{s}</div>
            </div>
          ))}
        </div>
      </div>

      {policyEval && (
        <div className="panel" style={{ marginBottom: "18px" }}>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "12px",
              flexWrap: "wrap",
              marginBottom: "8px",
            }}
          >
            <div>
              <h3 style={{ margin: 0, fontSize: "14px", fontWeight: 600 }}>
                Policy Evaluation ·{" "}
                <span className="mono">
                  {policyEval.policy_id} v{policyEval.policy_version}
                </span>
              </h3>
              <div className="mono" style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                policy_sha256: {policyEval.policy_sha256}
              </div>
            </div>
            <span className={`state-tag ${policyEval.final_disposition}`}>
              {policyEval.final_disposition}
            </span>
          </div>

          {policyEval.violations.length > 0 ? (
            <ul style={{ margin: "8px 0 0", paddingLeft: "18px", fontSize: "13px" }}>
              {policyEval.violations.map((v) => (
                <li key={v} className="mono" style={{ color: "#fca5a5", marginBottom: "2px" }}>
                  {v}
                </li>
              ))}
            </ul>
          ) : (
            <p style={{ margin: "6px 0 0", fontSize: "13px", color: "var(--accept)" }}>
              Zero policy budget or blocked-category violations.
            </p>
          )}

          {(policyEval.applied_waivers.length > 0 || policyEval.expired_waivers.length > 0) && (
            <div style={{ marginTop: "10px", fontSize: "12px", color: "var(--text-secondary)" }}>
              Applied waivers: <span className="mono">{policyEval.applied_waivers.length}</span> ·
              Expired waivers: <span className="mono">{policyEval.expired_waivers.length}</span>
            </div>
          )}
        </div>
      )}

      <h3 className="section-heading">Module Health</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Module</th>
              <th>Status</th>
              <th className="n">Confidence</th>
              <th className="n">Checks Run</th>
              <th className="n">Unavailable</th>
            </tr>
          </thead>
          <tbody>
            {report.module_summaries.map((summary) => (
              <tr key={summary.module}>
                <td className="mono">{summary.module}</td>
                <td>
                  <span
                    className={`state-tag ${
                      summary.status === "ok"
                        ? "ACCEPT"
                        : summary.status === "partial"
                          ? "REVIEW"
                          : "QUARANTINE"
                    }`}
                  >
                    {summary.status.toUpperCase()}
                  </span>
                </td>
                <td className="n mono">{summary.confidence.toFixed(2)}</td>
                <td className="n mono">{summary.checks_executed.length}</td>
                <td className="n mono">{summary.checks_unavailable.length || "—"}</td>
              </tr>
            ))}
            {report.module_summaries.length === 0 && (
              <tr>
                <td colSpan={5} style={{ color: "var(--text-muted)" }}>
                  No module summaries reported.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <h3 className="section-heading">Cryptographic Audit &amp; Signature</h3>
      <div className="panel mono" style={{ fontSize: "12px" }}>
        <div>
          Audit Chain:{" "}
          {chainOk === false
            ? "BROKEN"
            : report.audit
              ? `Verified (${report.audit.entries} entries)`
              : "No audit reference"}
        </div>
        <div style={{ marginTop: "4px", color: "var(--text-secondary)" }}>
          Report Signature:{" "}
          {report.signature
            ? `Ed25519 (${report.signature.public_key})`
            : "Not signed"}
        </div>
      </div>
    </section>
  );
}

function SourcesTab({ report }: { report: Report }) {
  if (report.source_risks.length === 0) {
    return (
      <div className="panel">
        <p style={{ margin: 0, color: "var(--text-secondary)" }}>
          No contributor, batch, or source provenance CSV was supplied for this dataset.
        </p>
      </div>
    );
  }

  const ordered = [...report.source_risks].sort((a, b) => b.risk_score - a.risk_score);

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Source</th>
            <th>Type</th>
            <th className="n">Samples</th>
            <th className="n">Flagged</th>
            <th className="n">Flag Ratio</th>
            <th className="n">Risk Score</th>
            <th>Top Categories</th>
            <th>Disposition</th>
          </tr>
        </thead>
        <tbody>
          {ordered.map((risk) => (
            <tr key={`${risk.source_type}:${risk.source_key}`}>
              <td className="mono">{risk.source_key}</td>
              <td>{risk.source_type}</td>
              <td className="n mono">{risk.sample_count}</td>
              <td className="n mono">{risk.flagged_count}</td>
              <td className="n mono">{(risk.flag_ratio * 100).toFixed(0)}%</td>
              <td className="n mono">{risk.risk_score.toFixed(1)}</td>
              <td className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                {risk.top_categories.join(", ") || "—"}
              </td>
              <td>
                <span className={`state-tag ${risk.recommended_disposition}`}>
                  {risk.recommended_disposition}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RemediationTab({
  report,
  onRemediated,
}: {
  report: Report;
  onRemediated: () => void;
}) {
  const [excludeDispositions, setExcludeDispositions] = useState<Disposition[]>(["QUARANTINE"]);
  const [excludeSources, setExcludeSources] = useState<string[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const totalSamples = Number(subjectValue(report, "dataset", "samples")) || 0;

  const previewStats = useMemo(() => {
    const flaggedIds = new Set<string>();
    const dispSet = new Set(excludeDispositions);
    const srcSet = new Set(excludeSources);

    for (const f of report.findings) {
      if (dispSet.has(f.recommended_disposition)) {
        flaggedIds.add(f.asset_id);
      }
      if (srcSet.size > 0) {
        const keys = [
          String(f.evidence.source_key ?? ""),
          String(f.evidence.contributor_id ?? ""),
          String(f.evidence.batch_id ?? ""),
          String(f.evidence.source_id ?? ""),
        ];
        if (keys.some((k) => k && srcSet.has(k))) {
          flaggedIds.add(f.asset_id);
        }
      }
    }

    // Also include sample_count for any explicitly selected sources not fully enumerated in findings
    let sourceMinimum = 0;
    for (const r of report.source_risks) {
      if (srcSet.has(r.source_key)) {
        sourceMinimum += r.sample_count;
      }
    }
    const estimatedRemoved = Math.min(totalSamples, Math.max(flaggedIds.size, sourceMinimum));
    return {
      flaggedByFindings: flaggedIds.size,
      estimatedRemoved,
      estimatedClean: Math.max(0, totalSamples - estimatedRemoved),
    };
  }, [report, excludeDispositions, excludeSources, totalSamples]);

  function toggleDisposition(d: Disposition) {
    setExcludeDispositions((prev) =>
      prev.includes(d) ? prev.filter((item) => item !== d) : [...prev, d],
    );
  }

  function toggleSource(sourceKey: string) {
    setExcludeSources((prev) =>
      prev.includes(sourceKey) ? prev.filter((item) => item !== sourceKey) : [...prev, sourceKey],
    );
  }

  async function handleDownload() {
    setRunning(true);
    setError(null);
    setSuccessMsg(null);
    try {
      const blob = await postRemediate(excludeDispositions, excludeSources);
      triggerBlobDownload(blob, "cv_assure_clean_dataset.zip");
      setSuccessMsg(
        "Clean dataset package downloaded with signed remediation_manifest.json and re-indexed annotations.",
      );
      onRemediated();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }

  return (
    <section className="panel">
      <h2 className="panel-title">Atomic Dataset Sanitization</h2>
      <p className="panel-sub">
        Exclude compromised assets and high-risk sources, re-index COCO/YOLO annotations without
        dangling IDs, and package a cryptographically signed remediation manifest.
      </p>

      {error && <div className="alert-error">{error}</div>}
      {successMsg && (
        <div
          className="alert-info"
          style={{ borderColor: "var(--accept-border)", color: "var(--accept)" }}
        >
          {successMsg}
        </div>
      )}

      <div className="input-row" style={{ marginBottom: "18px" }}>
        <div>
          <h3 className="section-heading" style={{ marginTop: 0 }}>
            Exclude Dispositions
          </h3>
          <div className="check-list">
            {(["QUARANTINE", "REVIEW"] as const).map((d) => (
              <label key={d} className="check-item">
                <span style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                  <input
                    type="checkbox"
                    checked={excludeDispositions.includes(d)}
                    onChange={() => toggleDisposition(d)}
                  />
                  <span className={`state-tag ${d}`}>{d}</span>
                </span>
                <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                  {
                    new Set(
                      report.findings
                        .filter((f) => f.recommended_disposition === d)
                        .map((f) => f.asset_id),
                    ).size
                  }{" "}
                  assets
                </span>
              </label>
            ))}
          </div>
        </div>

        <div>
          <h3 className="section-heading" style={{ marginTop: 0 }}>
            Exclude Sources
          </h3>
          {report.source_risks.length === 0 ? (
            <div className="alert-info" style={{ marginBottom: 0 }}>
              No source provenance metadata present in this run.
            </div>
          ) : (
            <div className="check-list" style={{ maxHeight: "220px", overflowY: "auto" }}>
              {[...report.source_risks]
                .sort((a, b) => b.risk_score - a.risk_score)
                .map((risk) => (
                  <label key={risk.source_key} className="check-item">
                    <span style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                      <input
                        type="checkbox"
                        checked={excludeSources.includes(risk.source_key)}
                        onChange={() => toggleSource(risk.source_key)}
                      />
                      <span className="mono" style={{ fontSize: "12px" }}>
                        {risk.source_key}
                      </span>
                    </span>
                    <span
                      className="mono"
                      style={{ fontSize: "12px", color: "var(--text-secondary)" }}
                    >
                      risk {risk.risk_score.toFixed(0)} · {risk.sample_count} samples
                    </span>
                  </label>
                ))}
            </div>
          )}
        </div>
      </div>

      <div
        className="panel-elevated"
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "16px",
          flexWrap: "wrap",
        }}
      >
        <div className="mono" style={{ fontSize: "13px" }}>
          Preview: original={totalSamples} · estimated_remove={previewStats.estimatedRemoved} ·
          estimated_clean={previewStats.estimatedClean}
        </div>
        <button
          type="button"
          className="btn btn-primary"
          disabled={running || (excludeDispositions.length === 0 && excludeSources.length === 0)}
          onClick={handleDownload}
        >
          <DownloadIcon />
          {running ? "Sanitizing..." : "Sanitize & Download Clean Dataset (.zip)"}
        </button>
      </div>
    </section>
  );
}

function DiffTab() {
  const [baselineFile, setBaselineFile] = useState<File | null>(null);
  const [diffResult, setDiffResult] = useState<DiffResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  async function runDiff(file: File) {
    setBaselineFile(file);
    setRunning(true);
    setError(null);
    try {
      const result = await postDiff(file);
      setDiffResult(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setDiffResult(null);
    } finally {
      setRunning(false);
    }
  }

  return (
    <section>
      <div className="panel" style={{ marginBottom: "18px" }}>
        <h2 className="panel-title">Regression Diff Gate</h2>
        <p className="panel-sub">
          Compare the active assurance report against an earlier baseline report.json to detect
          disposition regressions, severity deltas, and newly introduced findings.
        </p>

        {error && <div className="alert-error">{error}</div>}

        <input
          ref={inputRef}
          type="file"
          accept=".json,application/json"
          style={{ display: "none" }}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void runDiff(file);
          }}
        />

        <div style={{ display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={running}
            onClick={() => inputRef.current?.click()}
          >
            <UploadIcon />
            {running ? "Comparing..." : "Upload Baseline report.json"}
          </button>
          {baselineFile && (
            <span className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
              Baseline: {baselineFile.name}
            </span>
          )}
        </div>
      </div>

      {diffResult && (
        <div>
          <div
            className="panel"
            style={{
              marginBottom: "16px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "12px",
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              <DiffIcon />
              <span className="mono" style={{ fontSize: "15px", fontWeight: 600 }}>
                {diffResult.disposition_transition}
              </span>
            </div>
            <span className={`state-tag ${diffResult.regressed ? "QUARANTINE" : "ACCEPT"}`}>
              {diffResult.regressed ? "REGRESSED" : "NO REGRESSION"}
            </span>
          </div>

          <div className="kpi-grid" style={{ marginBottom: "18px" }}>
            {SEVERITIES.map((sev) => {
              const delta = diffResult.severity_delta[sev] ?? 0;
              return (
                <div key={sev} className="kpi-card">
                  <div className="kpi-num mono">
                    {delta > 0 ? `+${delta}` : delta}
                  </div>
                  <div className="kpi-label">{sev} DELTA</div>
                </div>
              );
            })}
          </div>

          <div className="input-row">
            <div className="panel">
              <h3 className="section-heading" style={{ marginTop: 0 }}>
                New Findings ({diffResult.new_findings.length})
              </h3>
              {diffResult.new_findings.length === 0 ? (
                <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: "13px" }}>
                  No new findings introduced.
                </p>
              ) : (
                <ul style={{ margin: 0, paddingLeft: "18px", fontSize: "12px" }}>
                  {diffResult.new_findings.map((f, idx) => (
                    <li key={`${f.asset_id}:${f.category}:${idx}`} className="mono">
                      [{f.severity}] {f.asset_id} · {f.category}
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="panel">
              <h3 className="section-heading" style={{ marginTop: 0 }}>
                Resolved Findings ({diffResult.resolved_findings.length})
              </h3>
              {diffResult.resolved_findings.length === 0 ? (
                <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: "13px" }}>
                  No prior findings resolved.
                </p>
              ) : (
                <ul style={{ margin: 0, paddingLeft: "18px", fontSize: "12px" }}>
                  {diffResult.resolved_findings.map((f, idx) => (
                    <li key={`${f.asset_id}:${f.category}:${idx}`} className="mono">
                      [{f.severity}] {f.asset_id} · {f.category}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          {diffResult.source_risk_deltas.length > 0 && (
            <>
              <h3 className="section-heading">Source Risk Deltas</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Source</th>
                      <th className="n">Baseline</th>
                      <th className="n">Current</th>
                      <th className="n">Delta</th>
                    </tr>
                  </thead>
                  <tbody>
                    {diffResult.source_risk_deltas.map((d) => (
                      <tr key={d.source_key}>
                        <td className="mono">{d.source_key}</td>
                        <td className="n mono">{d.baseline_score.toFixed(1)}</td>
                        <td className="n mono">{d.current_score.toFixed(1)}</td>
                        <td className="n mono">
                          {d.delta > 0 ? `+${d.delta.toFixed(1)}` : d.delta.toFixed(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}

function CoverageTab({ report }: { report: Report }) {
  const coverage = report.coverage;
  if (!coverage) {
    return (
      <div className="panel">
        <p style={{ margin: 0, color: "var(--text-secondary)" }}>
          This report carries no coverage statement.
        </p>
      </div>
    );
  }

  const sections: Array<[string, string[]]> = [
    ["Supported Attack & Threat Classes", coverage.supported_attacks],
    ["Unsupported / Out-of-Scope", coverage.unsupported_attacks],
    ["Operational Assumptions", coverage.assumptions],
    ["Statistical & Model Limitations", coverage.limitations],
  ];

  return (
    <div style={{ display: "grid", gap: "14px" }}>
      {sections.map(([title, items]) => (
        <div key={title} className="panel">
          <h3 className="section-heading" style={{ marginTop: 0 }}>
            {title}
          </h3>
          {items.length ? (
            <ul style={{ margin: 0, paddingLeft: "18px", fontSize: "13px" }}>
              {items.map((item) => (
                <li key={item} style={{ marginBottom: "4px", color: "var(--text-secondary)" }}>
                  {item}
                </li>
              ))}
            </ul>
          ) : (
            <p style={{ margin: 0, fontSize: "13px", color: "var(--text-muted)" }}>
              None recorded.
            </p>
          )}
        </div>
      ))}
    </div>
  );
}
