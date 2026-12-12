import { useState } from "react";
import { postSignIn, postSignUp } from "../api";
import type { AuthUser } from "../types";
import { ArrowRightIcon, CheckIcon, LockIcon, ShieldIcon } from "./Icons";

interface AuthScreenProps {
  mode: "signin" | "signup";
  onModeChange: (mode: "signin" | "signup") => void;
  onBack: () => void;
  onAuthenticated: (user: AuthUser) => void;
}

const PROOF = [
  "Twelve detectors across data, distribution, and model weights",
  "Policy-gated verdicts with time-boxed waivers",
  "Ed25519-signed reports and hash-chained audit logs",
  "Atomic clean-dataset export with a signed manifest",
];

export function AuthScreen({ mode, onModeChange, onBack, onAuthenticated }: AuthScreenProps) {
  const [name, setName] = useState("");
  const [organization, setOrganization] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const isSignUp = mode === "signup";

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);

    if (isSignUp && password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }

    setSubmitting(true);
    try {
      const result = isSignUp
        ? await postSignUp({
            email: email.trim(),
            password,
            name: name.trim(),
            organization: organization.trim(),
          })
        : await postSignIn(email.trim(), password);
      onAuthenticated(result.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth">
      <aside className="auth-aside">
        <button type="button" className="mk-brand auth-brand" onClick={onBack}>
          <span className="mk-mark">
            <ShieldIcon />
          </span>
          <span className="mk-wordmark">
            cv-assure
            <span className="mk-ver mono">v2.0</span>
          </span>
        </button>

        <div className="auth-aside-body">
          <span className="mk-eyebrow mono">ASSURANCE, NOT ASSUMPTION</span>
          <h2>Evidence for every claim you make about a model.</h2>
          <p>
            A working console for dataset forensics, weight verification, policy gates, and
            reproducible remediation — built for security engineers who have to show their work.
          </p>

          <ul className="mk-list auth-proof">
            {PROOF.map((item) => (
              <li key={item}>
                <CheckIcon /> {item}
              </li>
            ))}
          </ul>
        </div>

        <div className="auth-aside-foot mono">
          <LockIcon />
          <span>Sessions are HttpOnly · passwords use scrypt · no external identity provider</span>
        </div>
      </aside>

      <main className="auth-main">
        <div className="auth-card">
          <button type="button" className="auth-back mono" onClick={onBack}>
            ← Back to home
          </button>

          <h1>{isSignUp ? "Create your workspace" : "Sign in to cv-assure"}</h1>
          <p className="auth-sub">
            {isSignUp
              ? "One account for the hosted assurance console. Offline installs do not require an account."
              : "Enter the credentials for your assurance workspace."}
          </p>

          {error && <div className="alert-error">{error}</div>}

          <form onSubmit={handleSubmit} noValidate>
            {isSignUp && (
              <div className="auth-row">
                <label className="auth-field">
                  <span className="field-label">Name</span>
                  <input
                    className="text-input"
                    type="text"
                    autoComplete="name"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Ada Lovelace"
                  />
                </label>
                <label className="auth-field">
                  <span className="field-label">Organization</span>
                  <input
                    className="text-input"
                    type="text"
                    autoComplete="organization"
                    value={organization}
                    onChange={(e) => setOrganization(e.target.value)}
                    placeholder="Acme Security"
                  />
                </label>
              </div>
            )}

            <label className="auth-field">
              <span className="field-label">Work email</span>
              <input
                className="text-input"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@company.com"
              />
            </label>

            <label className="auth-field">
              <span className="field-label">Password</span>
              <input
                className="text-input"
                type="password"
                autoComplete={isSignUp ? "new-password" : "current-password"}
                required
                minLength={isSignUp ? 8 : undefined}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={isSignUp ? "At least 8 characters" : "Your password"}
              />
            </label>

            <button type="submit" className="mk-btn-primary auth-submit" disabled={submitting}>
              {submitting
                ? isSignUp
                  ? "Creating workspace…"
                  : "Signing in…"
                : isSignUp
                  ? "Create account"
                  : "Sign in"}
              {!submitting && <ArrowRightIcon />}
            </button>
          </form>

          <p className="auth-switch">
            {isSignUp ? "Already have an account?" : "New to cv-assure?"}{" "}
            <button
              type="button"
              className="auth-switch-btn"
              onClick={() => {
                setError(null);
                onModeChange(isSignUp ? "signin" : "signup");
              }}
            >
              {isSignUp ? "Sign in" : "Create an account"}
            </button>
          </p>

          <p className="auth-fine mono">
            Hosted workspaces authenticate locally. If this instance runs in air-gapped mode, the
            console opens without an account.
          </p>
        </div>
      </main>
    </div>
  );
}
