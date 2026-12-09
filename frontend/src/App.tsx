import { useCallback, useEffect, useRef, useState } from "react";
import { downloadEndpoint, getAuditVerify, getReport, getStatus } from "./api";
import { AssuranceConsole } from "./components/AssuranceConsole";
import { AuditConfigurator } from "./components/AuditConfigurator";
import {
  ChevronDownIcon,
  DownloadIcon,
  PlusIcon,
  ShieldIcon,
  TerminalIcon,
} from "./components/Icons";
import { OfflineModal } from "./components/OfflineModal";
import type { PlatformStatus, Report } from "./types";

export default function App() {
  const [status, setStatus] = useState<PlatformStatus | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [chainOk, setChainOk] = useState<boolean | null>(null);
  const [view, setView] = useState<"configure" | "console">("configure");
  const [showOfflineModal, setShowOfflineModal] = useState(false);
  const [showExportMenu, setShowExportMenu] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const exportRef = useRef<HTMLDivElement>(null);

  const refreshAudit = useCallback(() => {
    getAuditVerify()
      .then((res) => setChainOk(res.ok))
      .catch(() => setChainOk(null));
  }, []);

  useEffect(() => {
    let active = true;
    getStatus()
      .then((st) => {
        if (!active) return;
        setStatus(st);
        if (st.has_report) {
          getReport()
            .then((rep) => {
              if (!active) return;
              setReport(rep);
              setView("console");
              refreshAudit();
            })
            .catch(() => {
              if (active) setView("configure");
            });
        }
      })
      .catch(() => {
        /* fallback: attempt report fetch for legacy static serve */
        getReport()
          .then((rep) => {
            if (!active) return;
            setReport(rep);
            setView("console");
            refreshAudit();
          })
          .catch(() => {
            if (active) setView("configure");
          });
      });
    return () => {
      active = false;
    };
  }, [refreshAudit]);

  useEffect(() => {
    function handleOutside(e: MouseEvent) {
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setShowExportMenu(false);
      }
    }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  function handleScanComplete(newReport: Report) {
    setReport(newReport);
    setStatus((prev) => (prev ? { ...prev, has_report: true } : prev));
    setView("console");
    refreshAudit();
  }

  async function handleExport(path: string, filename: string) {
    setShowExportMenu(false);
    setExportError(null);
    try {
      await downloadEndpoint(path, filename);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : String(err));
    }
  }

  const modeLabel = status?.mode === "online" ? "ONLINE" : "AIR-GAPPED LOCAL";

  return (
    <div>
      <header className="topbar">
        <div className="topbar-left">
          <button
            type="button"
            className="brand-btn"
            onClick={() => setView(report ? "console" : "configure")}
          >
            <ShieldIcon />
            <span>cv-assure</span>
          </button>
          <span className="pill mono">v2.0</span>
          <span className={`pill mono ${status?.mode === "online" ? "online" : "offline"}`}>
            {modeLabel}
          </span>
        </div>

        <div className="topbar-actions">
          {report && view === "configure" && (
            <button type="button" className="btn btn-ghost" onClick={() => setView("console")}>
              Active Report
            </button>
          )}

          <button type="button" className="btn" onClick={() => setView("configure")}>
            <PlusIcon />
            New Audit
          </button>

          <button type="button" className="btn" onClick={() => setShowOfflineModal(true)}>
            <TerminalIcon />
            Run Offline (Air-Gapped)
          </button>

          {report && (
            <div className="dropdown" ref={exportRef}>
              <button
                type="button"
                className="btn"
                aria-expanded={showExportMenu}
                onClick={() => setShowExportMenu((prev) => !prev)}
              >
                <DownloadIcon />
                Export
                <ChevronDownIcon />
              </button>

              {showExportMenu && (
                <div className="dropdown-menu" role="menu">
                  <button
                    type="button"
                    className="dropdown-item"
                    role="menuitem"
                    onClick={() => void handleExport("/api/export/html", "cv_assure_dossier.html")}
                  >
                    <span>HTML Dossier</span>
                    <span className="dropdown-ext mono">.html</span>
                  </button>
                  <button
                    type="button"
                    className="dropdown-item"
                    role="menuitem"
                    onClick={() => void handleExport("/api/export/sarif", "cv_assure.sarif")}
                  >
                    <span>SARIF 2.1.0</span>
                    <span className="dropdown-ext mono">.sarif</span>
                  </button>
                  <button
                    type="button"
                    className="dropdown-item"
                    role="menuitem"
                    onClick={() =>
                      void handleExport("/api/export/bundle", "cv_assure_audit_bundle.zip")
                    }
                  >
                    <span>Signed Audit Bundle</span>
                    <span className="dropdown-ext mono">.zip</span>
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </header>

      {exportError && (
        <div className="page-shell" style={{ paddingBottom: 0 }}>
          <div className="alert-error">{exportError}</div>
        </div>
      )}

      {view === "configure" || !report ? (
        <AuditConfigurator
          status={status}
          onScanComplete={handleScanComplete}
          onOpenOffline={() => setShowOfflineModal(true)}
        />
      ) : (
        <AssuranceConsole report={report} chainOk={chainOk} onRefreshAudit={refreshAudit} />
      )}

      {showOfflineModal && <OfflineModal onClose={() => setShowOfflineModal(false)} />}
    </div>
  );
}
