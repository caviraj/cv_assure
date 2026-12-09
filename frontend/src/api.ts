import type { Disposition, Overlay, Report } from "./types";

const base = "";

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${base}${path}`, init);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = ((await response.json()) as { detail?: string }).detail ?? detail;
    } catch {
      /* body was not JSON */
    }
    throw new Error(`${response.status}: ${detail}`);
  }
  return (await response.json()) as T;
}

export const getReport = () => json<Report>("/api/report");

export const getAuditVerify = () =>
  json<{ ok: boolean; findings: unknown[] }>("/api/audit/verify");

export const postDisposition = (asset_id: string, disposition: Disposition, note = "") =>
  json<{ entry_id: number }>("/api/disposition", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ asset_id, disposition, note, analyst: "dashboard" }),
  });

export const imageUrl = (assetId: string) =>
  `/api/image/${encodeURIComponent(assetId)}`;

export const getOverlay = (assetId: string) =>
  json<Overlay>(`/api/overlay/${encodeURIComponent(assetId)}`);
