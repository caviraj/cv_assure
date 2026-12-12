import type {
  AuthState,
  AuthUser,
  DiffResult,
  Disposition,
  Overlay,
  PlatformStatus,
  Report,
} from "./types";

const base = "";

async function extractError(response: Response): Promise<string> {
  let detail = response.statusText || `HTTP ${response.status}`;
  try {
    const body = (await response.json()) as { detail?: string };
    if (body.detail) detail = body.detail;
  } catch {
    /* non-JSON body */
  }
  return `${response.status}: ${detail}`;
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${base}${path}`, init);
  if (!response.ok) {
    throw new Error(await extractError(response));
  }
  return (await response.json()) as T;
}

export const getStatus = () => json<PlatformStatus>("/api/status");

export interface SignUpPayload {
  email: string;
  password: string;
  name: string;
  organization: string;
}

export const getMe = () => json<AuthState>("/api/auth/me");

export const postSignUp = (payload: SignUpPayload) =>
  json<{ user: AuthUser }>("/api/auth/signup", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });

export const postSignIn = (email: string, password: string) =>
  json<{ user: AuthUser }>("/api/auth/signin", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ email, password }),
  });

export const postSignOut = () => json<{ ok: boolean }>("/api/auth/signout", { method: "POST" });

export const getReport = () => json<Report>("/api/report");

export const postScan = (formData: FormData) =>
  json<Report>("/api/scan", {
    method: "POST",
    body: formData,
  });

export async function postRemediate(
  exclude_dispositions: Disposition[],
  exclude_sources: string[],
): Promise<Blob> {
  const response = await fetch(`${base}/api/remediate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ exclude_dispositions, exclude_sources }),
  });
  if (!response.ok) {
    throw new Error(await extractError(response));
  }
  return response.blob();
}

export async function postDiff(baselineFile: File): Promise<DiffResult> {
  const form = new FormData();
  form.append("baseline_report", baselineFile);
  return json<DiffResult>("/api/diff", {
    method: "POST",
    body: form,
  });
}

export const getAuditVerify = () =>
  json<{ ok: boolean; detail?: string; findings: unknown[] }>("/api/audit/verify");

export const postDisposition = (asset_id: string, disposition: Disposition, note = "") =>
  json<{ entry_id: number; entry_hash: string }>("/api/disposition", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ asset_id, disposition, note, analyst: "dashboard" }),
  });

export const imageUrl = (assetId: string) =>
  `/api/image/${encodeURIComponent(assetId)}`;

export const getOverlay = (assetId: string) =>
  json<Overlay>(`/api/overlay/${encodeURIComponent(assetId)}`);

export async function downloadEndpoint(path: string, filename: string): Promise<void> {
  const response = await fetch(`${base}${path}`);
  if (!response.ok) {
    throw new Error(await extractError(response));
  }
  const blob = await response.blob();
  triggerBlobDownload(blob, filename);
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
