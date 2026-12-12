import { useCallback, useEffect, useRef, useState } from "react";
import {
  downloadEndpoint,
  getAuditVerify,
  getMe,
  getReport,
  getStatus,
  postSignOut,
} from "./api";
import { AssuranceConsole } from "./components/AssuranceConsole";
import { AuditConfigurator } from "./components/AuditConfigurator";
import { AuthScreen } from "./components/AuthScreen";
import { HomePage } from "./components/HomePage";
import {
  ChevronDownIcon,
  DownloadIcon,
  LogOutIcon,
  PlusIcon,
  ShieldIcon,
  UserIcon,
} from "./components/Icons";
import type { AuthUser, PlatformStatus, Report } from "./types";

type Route = "home" | "signin" | "signup" | "app";
type AppView = "configure" | "console";

function initials(user: AuthUser | null): string {
  const source = (user?.name || user?.email || "?").trim();
  const parts = source.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return source.slice(0, 2).toUpperCase();
}

export default function App() {
  const [booting, setBooting] = useState(true);
  const [status, setStatus] = useState<PlatformStatus | null>(null);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authRequired, setAuthRequired] = useState(false);
  const [route, setRoute] = useState<Route>("home");
  const [appView, setAppView] = useState<AppView>("configure");
  const [report, setReport] = useState<Report | null>(null);
  const [chainOk, setChainOk] = useState<boolean | null>(null);
  const [showExportMenu, setShowExportMenu] = useState(false);
  const [showAccountMenu, setShowAccountMenu] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const exportRef = useRef<HTMLDivElement>(null);
  const accountRef = useRef<HTMLDivElement>(null);

  const loadReport = useCallback(() => {
    getReport()
      .then((rep) => {
        setReport(rep);
        setAppView("console");
        getAuditVerify()
          .then((res) => setChainOk(res.ok))
          .catch(() => setChainOk(null));
      })
      .catch(() => {
        setReport(null);
        setAppView("configure");
      });
  }, []);

  useEffect(() => {
    let active = true;

    async function bootstrap() {
      const [meResult, statusResult] = await Promise.allSettled([getMe(), getStatus()]);

      if (!active) return;

      const me = meResult.status === "fulfilled" ? meResult.value : null;
      const platformStatus = statusResult.status === "fulfilled" ? statusResult.value : null;

      setStatus(platformStatus);
      setUser(me?.user ?? null);
      setAuthRequired(me?.auth_required ?? false);

      if (me && me.auth_required && !me.user) {
        setRoute("home");
      } else {
        setRoute("app");
        if (platformStatus?.has_report) loadReport();
      }

      setBooting(false);
    }

    void bootstrap();
    return () => {
      active = false;
    };
  }, [loadReport]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [route, appView]);

  useEffect(() => {
    function handleOutside(event: MouseEvent) {
      const target = event.target as Node;
      if (exportRef.current && !exportRef.current.contains(target)) {
        setShowExportMenu(false);
      }
      if (accountRef.current && !accountRef.current.contains(target)) {
        setShowAccountMenu(false);
      }
    }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);

  function handleAuthenticated(nextUser: AuthUser) {
    setUser(nextUser);
    setAuthRequired(true);
    setRoute("app");
    setAppView("configure");
    // Reattach to a report produced before this session signed out or reloaded.
    loadReport();
  }

  function handleScanComplete(newReport: Report) {
    setReport(newReport);
    setStatus((prev) => (prev ? { ...prev, has_report: true } : prev));
    setAppView("console");
    getAuditVerify()
      .then((res) => setChainOk(res.ok))
      .catch(() => setChainOk(null));
  }

  function openNewAudit() {
    setAppView("configure");
  }

  async function handleSignOut() {
    setShowAccountMenu(false);
    try {
      await postSignOut();
    } catch {
      /* the session may already be gone */
    }
    setUser(null);
    setReport(null);
    setChainOk(null);
    setAppView("configure");
    setRoute("home");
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

  if (booting) {
    return (
      <div className="boot">
        <span className="boot-mark">
          <ShieldIcon />
        </span>
        <span className="boot-text mono">initializing assurance console</span>
      </div>
    );
  }

  if (route === "home") {
    return (
      <HomePage
        status={status}
        authenticated={Boolean(user)}
        onSignIn={() => setRoute("signin")}
        onSignUp={() => setRoute("signup")}
        onEnter={() => setRoute("app")}
      />
    );
  }

  if (route === "signin" || route === "signup") {
    return (
      <AuthScreen
        mode={route}
        onModeChange={(mode) => setRoute(mode)}
        onBack={() => setRoute("home")}
        onAuthenticated={handleAuthenticated}
      />
    );
  }

  const online = status?.mode !== "offline";
  const modeLabel = online ? "ONLINE" : "AIR-GAPPED LOCAL";
  const displayName = user?.name || user?.email || "Local analyst";
  const organization = user?.organization || (online ? "" : "Local workspace");

  return (
    <div className="shell">
      <header className="appbar">
        <div className="appbar-left">
          <button
            type="button"
            className="appbar-brand"
            onClick={() => (report ? setAppView("console") : openNewAudit())}
          >
            <span className="appbar-mark">
              <ShieldIcon />
            </span>
            <span className="appbar-wordmark">cv-assure</span>
          </button>
          <span className="pill mono">v{status?.version ?? "2.0"}</span>
          <span className={`pill mono ${online ? "online" : "offline"}`}>{modeLabel}</span>
        </div>

        <nav className="appbar-nav" aria-label="Workspace">
          <button
            type="button"
            className={appView === "configure" ? "active" : ""}
            onClick={openNewAudit}
          >
            New Audit
          </button>
          <button
            type="button"
            className={appView === "console" && report ? "active" : ""}
            disabled={!report}
            onClick={() => report && setAppView("console")}
          >
            Assurance Console
          </button>
        </nav>

        <div className="appbar-actions">
          {report && (
            <div className="dropdown" ref={exportRef}>
              <button
                type="button"
                className="btn btn-sm"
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

          <button type="button" className="btn btn-sm" onClick={openNewAudit}>
            <PlusIcon />
            New Audit
          </button>

          <div className="account" ref={accountRef}>
            <button
              type="button"
              className="account-btn"
              aria-expanded={showAccountMenu}
              onClick={() => setShowAccountMenu((prev) => !prev)}
            >
              <span className="account-avatar mono">{initials(user)}</span>
              <span className="account-meta">
                <span className="account-name">{displayName}</span>
                {organization && <span className="account-org">{organization}</span>}
              </span>
              <ChevronDownIcon />
            </button>

            {showAccountMenu && (
              <div className="dropdown-menu account-menu" role="menu">
                <div className="account-menu-head">
                  <UserIcon />
                  <div>
                    <div className="account-name">{displayName}</div>
                    <div className="account-org mono">{user?.email ?? "local session"}</div>
                  </div>
                </div>
                <div className="account-menu-sep" />
                {authRequired ? (
                  <button
                    type="button"
                    className="dropdown-item"
                    role="menuitem"
                    onClick={() => void handleSignOut()}
                  >
                    <span>Sign out</span>
                    <LogOutIcon />
                  </button>
                ) : (
                  <div className="account-menu-note mono">
                    Air-gapped mode — accounts disabled
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      {exportError && (
        <div className="shell-banner">
          <div className="alert-error">{exportError}</div>
        </div>
      )}

      <main className="shell-main">
        {appView === "console" && report ? (
          <AssuranceConsole
            report={report}
            chainOk={chainOk}
            onRefreshAudit={() => {
              getAuditVerify()
                .then((res) => setChainOk(res.ok))
                .catch(() => setChainOk(null));
            }}
          />
        ) : (
          <AuditConfigurator status={status} onScanComplete={handleScanComplete} />
        )}
      </main>
    </div>
  );
}
