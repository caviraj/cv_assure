import { useEffect, useMemo, useState } from "react";
import { getAuditVerify, getOverlay, getReport, imageUrl, postDisposition } from "./api";
import type { Disposition, Finding, Overlay, Report } from "./types";

const SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW"] as const;
type Tab = "summary" | "findings" | "sources" | "coverage";

function subjectValue(report: Report, group: string, key: string): string {
  const bucket = report.subject?.[group];
  if (bucket && typeof bucket === "object") {
    const value = (bucket as Record<string, unknown>)[key];
    if (value === null || value === undefined || value === "") return "—";
    return String(value);
  }
  return "—";
}

export default function App() {
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("summary");
  const [chainOk, setChainOk] = useState<boolean | null>(null);
  const [selected, setSelected] = useState<Finding | null>(null);
  const [severity, setSeverity] = useState<string>("ALL");
  const [module, setModule] = useState<string>("ALL");
  const [source, setSource] = useState<string>("ALL");

  useEffect(() => {
    getReport()
      .then(setReport)
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
    getAuditVerify()
      .then((result) => setChainOk(result.ok))
      .catch(() => setChainOk(null));
  }, []);

  const modules = useMemo(() => {
    if (!report) return [];
    return Array.from(new Set(report.findings.map((f) => f.module))).sort();
  }, [report]);

  const sources = useMemo(() => {
    if (!report) return [];
    return Array.from(new Set(report.source_risks.map((risk) => risk.source_key))).sort();
  }, [report]);

  const sourceMatch = (finding: Finding, wanted: string) => {
    if (wanted === "ALL") return true;
    const value = String(finding.evidence.source_key ?? "");
    if (value === wanted) return true;
    const bare = wanted.split(":").pop() ?? wanted;
    return ["contributor_id", "batch_id", "source_id"].some(
      (key) => String(finding.evidence[key] ?? "") === bare,
    );
  };

  const visible = useMemo(() => {
    if (!report) return [];
    const order = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3 } as const;
    return report.findings
      .filter((f) => severity === "ALL" || f.severity === severity)
      .filter((f) => module === "ALL" || f.module === module)
      .filter((f) => sourceMatch(f, source))
      .slice()
      .sort(
        (a, b) => order[a.severity] - order[b.severity] || a.asset_id.localeCompare(b.asset_id),
      );
  }, [report, severity, module, source]);

  if (error) {
    return (
      <main className="main">
        <p className="error">Could not load the report: {error}</p>
        <p className="empty">
          Run <span className="mono">cv-assure scan</span> and start the server again.
        </p>
      </main>
    );
  }

  if (!report) {
    return (
      <main className="main">
        <p className="empty">Loading report…</p>
      </main>
    );
  }

  return (
    <div className="app">
      <aside className="rail">
        <div>
          <h1>cv-assure</h1>
          <p className="tagline">Assurance console · offline</p>
        </div>

        <dl>
          <div>
            <dt>run</dt>
            <dd className="mono">{report.run_id}</dd>
          </div>
          <div>
            <dt>dataset</dt>
            <dd>
              {subjectValue(report, "dataset", "format")} ·{" "}
              {subjectValue(report, "dataset", "samples")} samples
            </dd>
          </div>
          <div>
            <dt>model</dt>
            <dd className="mono">{subjectValue(report, "model", "sha256").slice(0, 18)}</dd>
          </div>
          <div>
            <dt>access</dt>
            <dd>{report.access_mode.replace("_", "-")}</dd>
          </div>
          <div>
            <dt>created</dt>
            <dd className="mono">{report.created_at.slice(0, 19).replace("T", " ")}</dd>
          </div>
        </dl>

        <div className="chain">
          <span className={`dot ${chainOk === null ? "" : chainOk ? "ok" : "bad"}`} />
          {chainOk === null
            ? "audit chain unchecked"
            : chainOk
              ? `audit chain intact · ${report.audit?.entries ?? 0} entries`
              : "audit chain BROKEN"}
        </div>
      </aside>

      <main className="main">
        <nav className="tabs" role="tablist">
          {(["summary", "findings", "sources", "coverage"] as const).map((name) => (
            <button
              key={name}
              role="tab"
              aria-selected={tab === name}
              onClick={() => setTab(name)}
            >
              {name === "summary"
                ? "Summary"
                : name === "findings"
                  ? "Findings"
                  : name === "sources"
                    ? "Sources"
                    : "Coverage"}
            </button>
          ))}
        </nav>

        {tab === "summary" && <Summary report={report} />}
        {tab === "findings" && (
          <>
            <div className="filters">
              <label>
                severity{" "}
                <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
                  <option value="ALL">all</option>
                  {SEVERITIES.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                module{" "}
                <select value={module} onChange={(e) => setModule(e.target.value)}>
                  <option value="ALL">all</option>
                  {modules.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                source{" "}
                <select value={source} onChange={(e) => setSource(e.target.value)}>
                  <option value="ALL">all</option>
                  {sources.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>
              <span className="badge">{visible.length} shown</span>
            </div>

            {visible.length === 0 ? (
              <p className="empty">No findings match this filter.</p>
            ) : (
              <div className="strips">
                {visible.map((finding) => (
                  <button
                    key={`${finding.module}:${finding.category}:${finding.asset_id}`}
                    className="strip"
                    onClick={() => setSelected(finding)}
                  >
                    <span className={`spine ${finding.severity}`} />
                    <span>
                      <span className="asset mono">{finding.asset_id}</span>
                      <br />
                      <span className="cat">
                        {finding.category} · {finding.module}
                      </span>
                    </span>
                    <span className="bar" aria-hidden>
                      <span style={{ width: `${Math.round(finding.confidence * 100)}%` }} />
                    </span>
                    <span className="num">{finding.confidence.toFixed(2)}</span>
                  </button>
                ))}
              </div>
            )}
          </>
        )}

        {tab === "sources" && <Sources report={report} />}
        {tab === "coverage" && <Coverage report={report} />}
      </main>

      {selected && <Detail finding={selected} onClose={() => setSelected(null)} />}
    </div>
  );
}

function Summary({ report }: { report: Report }) {
  const counts = report.severity_counts ?? {};
  return (
    <>
      <section className="verdict">
        <div className={`seal ${report.overall_disposition}`}>{report.overall_disposition}</div>
        <div className="counts">
          {SEVERITIES.map((s) => (
            <div className="count" key={s}>
              <div className="n">{counts[s] ?? 0}</div>
              <div className="k">{s.toLowerCase()}</div>
            </div>
          ))}
        </div>
      </section>

      <h3 className="section-title">modules</h3>
      <table>
        <thead>
          <tr>
            <th>module</th>
            <th>status</th>
            <th>confidence</th>
            <th>checks run</th>
            <th>unavailable</th>
          </tr>
        </thead>
        <tbody>
          {report.module_summaries.map((summary) => (
            <tr key={summary.module}>
              <td>{summary.module}</td>
              <td>{summary.status}</td>
              <td className="n">{summary.confidence.toFixed(2)}</td>
              <td>{summary.checks_executed.length}</td>
              <td>{summary.checks_unavailable.length || "—"}</td>
            </tr>
          ))}
          {report.module_summaries.length === 0 && (
            <tr>
              <td colSpan={5} className="empty">
                No modules reported.
              </td>
            </tr>
          )}
        </tbody>
      </table>

      <h3 className="section-title">audit</h3>
      <p className="mono">
        {report.audit
          ? `chain ${report.audit.chain_verified === false ? "failed" : "verified"} · ${report.audit.entries} entries`
          : "no audit reference in this report"}
      </p>
    </>
  );
}

function Sources({ report }: { report: Report }) {
  if (report.source_risks.length === 0) {
    return (
      <p className="empty">
        No source-level provenance in this dataset, so risk cannot be attributed.
      </p>
    );
  }
  return (
    <table>
      <thead>
        <tr>
          <th>source</th>
          <th>type</th>
          <th>samples</th>
          <th>flagged</th>
          <th>ratio</th>
          <th>risk</th>
        </tr>
      </thead>
      <tbody>
        {report.source_risks.map((risk) => (
          <tr
            key={`${risk.source_type}:${risk.source_key}`}
            className={risk.risk_score >= 60 ? "flagged" : ""}
          >
            <td className="mono">{risk.source_key}</td>
            <td>{risk.source_type}</td>
            <td className="n">{risk.sample_count}</td>
            <td className="n">{risk.flagged_count}</td>
            <td className="n">{(risk.flag_ratio * 100).toFixed(0)}%</td>
            <td className="n">{risk.risk_score.toFixed(0)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Coverage({ report }: { report: Report }) {
  const coverage = report.coverage;
  if (!coverage) return <p className="empty">This report carries no coverage statement.</p>;
  const block = (title: string, items: string[]) => (
    <>
      <h3 className="section-title">{title}</h3>
      {items.length ? (
        <ul className="plain">
          {items.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      ) : (
        <p className="empty">None recorded.</p>
      )}
    </>
  );
  return (
    <>
      {block("detects", coverage.supported_attacks)}
      {block("does not detect", coverage.unsupported_attacks)}
      {block("assumptions", coverage.assumptions)}
      {block("limitations", coverage.limitations)}
    </>
  );
}

function Detail({ finding, onClose }: { finding: Finding; onClose: () => void }) {
  const [message, setMessage] = useState<string | null>(null);
  const [overlay, setOverlay] = useState<Overlay | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(true);

  useEffect(() => {
    let live = true;
    setOverlay(null);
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
    try {
      const result = await postDisposition(finding.asset_id, disposition, finding.reason);
      setMessage(`Recorded as ${disposition} · audit entry ${result.entry_id}`);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <aside className="detail" role="dialog" aria-label="Finding detail">
      <button onClick={onClose}>close</button>
      <h2 className="mono">{finding.asset_id}</h2>
      <p className="cat">
        {finding.category} · {finding.module} · {finding.severity}
      </p>
      <p>{finding.reason}</p>

      <div className="visual">
        <img
          className="preview"
          alt={`sample ${finding.asset_id}`}
          src={imageUrl(finding.asset_id)}
          onError={(event) => {
            (event.currentTarget as HTMLImageElement).style.display = "none";
          }}
        />
        {overlay?.heatmap_png && showHeatmap && (
          <img
            className="heatmap"
            alt="high-frequency evidence heatmap"
            src={`data:image/png;base64,${overlay.heatmap_png}`}
          />
        )}
        {overlay && overlay.bboxes.length > 0 && (
          <svg
            className="boxes"
            viewBox={`0 0 ${overlay.width} ${overlay.height}`}
            preserveAspectRatio="none"
            aria-label="annotation bounding boxes"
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
      <div className="visual-tools">
        <button onClick={() => setShowHeatmap((value) => !value)}>
          {showHeatmap ? "hide heatmap" : "show heatmap"}
        </button>
        <span className="badge">
          {overlay ? overlay.bboxes.length : 0} boxes
        </span>
      </div>

      <h3 className="section-title">evidence</h3>
      <pre>{JSON.stringify(finding.evidence, null, 2)}</pre>

      <div className="actions">
        {(["ACCEPT", "REVIEW", "QUARANTINE"] as const).map((d) => (
          <button key={d} onClick={() => record(d)}>
            {d.toLowerCase()}
          </button>
        ))}
      </div>
      {message && <p className="mono">{message}</p>}
    </aside>
  );
}
