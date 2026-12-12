import {
  AlertIcon,
  ArrowRightIcon,
  CheckIcon,
  DiffIcon,
  GitHubIcon,
  LayersIcon,
  LockIcon,
  ServerIcon,
  ShieldIcon,
  SlidersIcon,
  TerminalIcon,
} from "./Icons";
import type { PlatformStatus } from "../types";

const OFFLINE_REPO = "https://github.com/caviraj/cv_assure";

interface HomePageProps {
  status: PlatformStatus | null;
  authenticated: boolean;
  onSignIn: () => void;
  onSignUp: () => void;
  onEnter: () => void;
}

const CONTROLS = [
  {
    icon: LayersIcon,
    title: "Data integrity",
    body: "Perceptual and FFT duplicate flooding, Confident-Learning label flips, geometry checks, and kNN out-of-distribution scoring across every asset.",
  },
  {
    icon: AlertIcon,
    title: "Backdoor detection",
    body: "Spatial high-frequency trigger screening, PCA/ICA activation clustering, and per-class SVD spectral signatures for poisoned corpora.",
  },
  {
    icon: ShieldIcon,
    title: "Model integrity",
    body: "SHA-256 weight substitution checks, parameter statistics, Neural-Cleanse reconstruction, behavioral fingerprinting, and STRIP fallback.",
  },
  {
    icon: DiffIcon,
    title: "Distribution shift",
    body: "Separates benign operational drift — lighting, sensor, weather — from localized edits and contributor-level manipulation.",
  },
  {
    icon: LockIcon,
    title: "Cryptographic provenance",
    body: "Ed25519-signed reports and hash-chained JSONL audit trails with head anchors, verifiable without trusting the server.",
  },
  {
    icon: SlidersIcon,
    title: "Policy and remediation",
    body: "Declarative YAML gates with time-boxed waivers, SARIF 2.1.0 and HTML dossiers, plus atomic re-indexed clean dataset export.",
  },
];

const PIPELINE = [
  {
    step: "01",
    title: "Ingest",
    body: "Drop a COCO or YOLO archive, optional model weights, provenance CSV, and a policy pack.",
  },
  {
    step: "02",
    title: "Inspect",
    body: "Run twelve detectors over data, distribution, and model weight integrity in a single pass.",
  },
  {
    step: "03",
    title: "Evaluate",
    body: "Apply your policy: severity budgets, blocked categories, and time-boxed waivers decide the verdict.",
  },
  {
    step: "04",
    title: "Remediate",
    body: "Quarantine compromised assets and sources, then export a re-indexed clean dataset atomically.",
  },
  {
    step: "05",
    title: "Prove",
    body: "Sign the report with Ed25519, anchor the audit chain, and hand off a verifiable bundle.",
  },
];

function ProductPreview() {
  const findings = [
    ["batch_07/img_0142.jpg", "backdoor_trigger", "CRITICAL"],
    ["batch_07/img_0198.jpg", "backdoor_trigger", "CRITICAL"],
    ["batch_03/img_0061.jpg", "label_flip", "HIGH"],
    ["batch_11/img_0233.jpg", "near_duplicate", "MEDIUM"],
    ["batch_03/img_0090.jpg", "out_of_distribution", "MEDIUM"],
  ] as const;

  return (
    <div className="mk-preview" aria-label="Example assurance console">
      <div className="mk-preview-bar">
        <span className="mk-preview-dots">
          <i />
          <i />
          <i />
        </span>
        <span className="mk-preview-title mono">assurance console</span>
        <span className="mk-preview-tag mono">SAMPLE</span>
      </div>

      <div className="mk-preview-body">
        <div className="mk-preview-run mono">
          <span>run · 7f3c9a21</span>
          <span className="mk-preview-verified">
            <CheckIcon /> ed25519 verified
          </span>
        </div>

        <div className="mk-preview-verdict">
          <div>
            <div className="mk-preview-label">POLICY VERDICT</div>
            <div className="mk-preview-value">REVIEW</div>
          </div>
          <div className="mk-preview-kpis">
            <div>
              <b>2</b>
              <span>CRIT</span>
            </div>
            <div>
              <b>5</b>
              <span>HIGH</span>
            </div>
            <div>
              <b>11</b>
              <span>MED</span>
            </div>
            <div>
              <b>13</b>
              <span>LOW</span>
            </div>
          </div>
        </div>

        <div className="mk-preview-tabs mono">
          <span className="active">Summary</span>
          <span>Findings 31</span>
          <span>Sources 6</span>
          <span>Remediation</span>
          <span>Diff</span>
        </div>

        <div className="mk-preview-list">
          {findings.map(([asset, category, severity]) => (
            <div className="mk-preview-row" key={asset}>
              <span className={`mk-rail ${severity}`} />
              <span className="mk-preview-asset mono">
                {asset}
                <em className="mono">{category}</em>
              </span>
              <span className={`mk-sev ${severity}`}>{severity}</span>
            </div>
          ))}
        </div>

        <div className="mk-preview-foot mono">
          <span>audit chain · 128 entries</span>
          <span>policy · default_strict v1</span>
        </div>
      </div>
    </div>
  );
}

export function HomePage({ status, authenticated, onSignIn, onSignUp, onEnter }: HomePageProps) {
  const mode = status?.mode === "offline" ? "AIR-GAPPED LOCAL" : "HOSTED";

  return (
    <div className="mk">
      <header className="mk-nav">
        <a className="mk-brand" href="#top" aria-label="cv-assure home">
          <span className="mk-mark">
            <ShieldIcon />
          </span>
          <span className="mk-wordmark">
            cv-assure
            <span className="mk-ver mono">v2.0</span>
          </span>
        </a>

        <nav className="mk-links" aria-label="Sections">
          <a href="#platform">Platform</a>
          <a href="#pipeline">Pipeline</a>
          <a href="#deployment">Deployment</a>
        </nav>

        <div className="mk-nav-actions">
          <span className="mk-env mono">{mode}</span>
          {authenticated ? (
            <button type="button" className="mk-cta" onClick={onEnter}>
              Open console <ArrowRightIcon />
            </button>
          ) : (
            <>
              <button type="button" className="mk-linkbtn" onClick={onSignIn}>
                Sign in
              </button>
              <button type="button" className="mk-cta" onClick={onSignUp}>
                Start an audit <ArrowRightIcon />
              </button>
            </>
          )}
        </div>
      </header>

      <main id="top">
        <section className="mk-hero">
          <div className="mk-hero-copy">
            <span className="mk-eyebrow mono">COMPUTER VISION SECURITY &amp; ASSURANCE</span>
            <h1>
              Ship vision models
              <br />
              you can <em>defend</em>.
            </h1>
            <p className="mk-lede">
              cv-assure audits training data, weights, and distribution shift before a model reaches
              production — then signs the evidence, gates it with policy, and hands you a clean
              dataset you can rebuild from.
            </p>

            <div className="mk-hero-actions">
              {authenticated ? (
                <button type="button" className="mk-btn-primary" onClick={onEnter}>
                  Open the assurance console <ArrowRightIcon />
                </button>
              ) : (
                <button type="button" className="mk-btn-primary" onClick={onSignUp}>
                  Start an audit <ArrowRightIcon />
                </button>
              )}
              <a className="mk-btn-secondary" href="#deployment">
                Offline deployment <GitHubIcon />
              </a>
            </div>

            <div className="mk-hero-note mono">
              <span>
                <CheckIcon /> No outbound calls
              </span>
              <span>
                <CheckIcon /> CPU-only
              </span>
              <span>
                <CheckIcon /> Ed25519 provenance
              </span>
            </div>
          </div>

          <div className="mk-hero-visual">
            <div className="mk-glow" aria-hidden="true" />
            <ProductPreview />
          </div>
        </section>

        <section className="mk-metrics" aria-label="Platform facts">
          {[
            ["5", "attack classes detected", "trigger · flip · dupe · swap · tamper"],
            ["12", "detectors in one pass", "data · distribution · model"],
            ["6", "console views", "findings to clean export"],
            ["0", "outbound requests", "fully air-gapped capable"],
          ].map(([value, label, sub]) => (
            <div className="mk-metric" key={label}>
              <div className="mk-metric-value mono">{value}</div>
              <div className="mk-metric-label">{label}</div>
              <div className="mk-metric-sub mono">{sub}</div>
            </div>
          ))}
        </section>

        <section id="platform" className="mk-section">
          <div className="mk-section-head">
            <span className="mk-eyebrow mono">PLATFORM</span>
            <h2>Every control a vision model needs, in one console.</h2>
            <p>
              The same engine runs hosted here and inside your air-gapped enclave. Nothing is
              downloaded at runtime, and no dataset leaves the workspace you choose.
            </p>
          </div>

          <div className="mk-controls">
            {CONTROLS.map(({ icon: Icon, title, body }) => (
              <article className="mk-control" key={title}>
                <span className="mk-control-icon">
                  <Icon />
                </span>
                <h3>{title}</h3>
                <p>{body}</p>
              </article>
            ))}
          </div>
        </section>

        <section id="pipeline" className="mk-section mk-section-band">
          <div className="mk-section-head">
            <span className="mk-eyebrow mono">PIPELINE</span>
            <h2>Five stages between upload and signed verdict.</h2>
            <p>
              Every stage is deterministic for a given seed, so a rerun on a clean machine
              reproduces the same report hash.
            </p>
          </div>

          <ol className="mk-steps">
            {PIPELINE.map(({ step, title, body }) => (
              <li className="mk-step" key={step}>
                <span className="mk-step-num mono">{step}</span>
                <h3>{title}</h3>
                <p>{body}</p>
              </li>
            ))}
          </ol>
        </section>

        <section id="deployment" className="mk-section">
          <div className="mk-section-head">
            <span className="mk-eyebrow mono">DEPLOYMENT</span>
            <h2>Hosted for speed. Air-gapped when it matters.</h2>
            <p>
              Proprietary datasets can be audited on a disconnected workstation or closed CI runner
              with the identical Python core.
            </p>
          </div>

          <div className="mk-deploy">
            <article className="mk-deploy-card">
              <div className="mk-deploy-head">
                <ServerIcon />
                <h3>Hosted workspace</h3>
                <span className="mk-deploy-tag mono">THIS APP</span>
              </div>
              <p>
                Upload from the browser, run the full pipeline, and download the signed bundle.
                Accounts keep each analyst's session separate; uploads are bounded and never exposed
                outside the workspace.
              </p>
              <ul className="mk-list">
                <li>
                  <CheckIcon /> Browser upload with zip-slip and size guards
                </li>
                <li>
                  <CheckIcon /> Signed exports: HTML dossier, SARIF 2.1.0, audit bundle
                </li>
                <li>
                  <CheckIcon /> Regression diff against any baseline report
                </li>
              </ul>
              {authenticated ? (
                <button type="button" className="mk-btn-primary" onClick={onEnter}>
                  Open console <ArrowRightIcon />
                </button>
              ) : (
                <button type="button" className="mk-btn-primary" onClick={onSignUp}>
                  Create an account <ArrowRightIcon />
                </button>
              )}
            </article>

            <article className="mk-deploy-card mk-deploy-offline">
              <div className="mk-deploy-head">
                <TerminalIcon />
                <h3>Air-gapped build</h3>
                <span className="mk-deploy-tag mono">OFFLINE</span>
              </div>
              <p>
                Clone the repository and run the whole platform locally: Docker or the Python CLI,
                loopback only, with no CDN assets and no model auto-downloads.
              </p>
              <pre className="mk-code mono">
                <code>{`git clone ${OFFLINE_REPO}.git
cd cv_assure
docker build -t cv-assure .
docker run --rm -p 127.0.0.1:7860:7860 cv-assure`}</code>
              </pre>
              <a
                className="mk-btn-secondary"
                href={OFFLINE_REPO}
                target="_blank"
                rel="noreferrer noopener"
              >
                <GitHubIcon /> Download the offline build
              </a>
            </article>
          </div>
        </section>

        <section className="mk-cta-band">
          <div>
            <span className="mk-eyebrow mono">READY WHEN YOU ARE</span>
            <h2>Run your first assurance audit in minutes.</h2>
            <p>No credit card, no external services, no data leaving the workspace.</p>
          </div>
          {authenticated ? (
            <button type="button" className="mk-btn-primary" onClick={onEnter}>
              Open console <ArrowRightIcon />
            </button>
          ) : (
            <div className="mk-cta-band-actions">
              <button type="button" className="mk-btn-primary" onClick={onSignUp}>
                Start an audit <ArrowRightIcon />
              </button>
              <button type="button" className="mk-btn-secondary" onClick={onSignIn}>
                Sign in
              </button>
            </div>
          )}
        </section>
      </main>

      <footer className="mk-footer">
        <div className="mk-brand">
          <span className="mk-mark">
            <ShieldIcon />
          </span>
          <span className="mk-wordmark">cv-assure</span>
        </div>
        <p className="mk-footer-note">
          Offline Computer Vision Security &amp; Assurance Framework · v{status?.version ?? "2.0.0"}
        </p>
        <div className="mk-footer-links">
          <a href="#platform">Platform</a>
          <a href="#pipeline">Pipeline</a>
          <a href={OFFLINE_REPO} target="_blank" rel="noreferrer noopener">
            <GitHubIcon /> Offline build
          </a>
        </div>
      </footer>
    </div>
  );
}
