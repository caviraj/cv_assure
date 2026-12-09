export type Severity = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type Disposition = "ACCEPT" | "REVIEW" | "QUARANTINE";

export interface Finding {
  asset_id: string;
  category: string;
  severity: Severity;
  confidence: number;
  reason: string;
  evidence: Record<string, unknown>;
  recommended_disposition: Disposition;
  module: string;
}

export interface SourceRisk {
  source_key: string;
  source_type: "contributor" | "batch" | "source";
  sample_count: number;
  flagged_count: number;
  flag_ratio: number;
  risk_score: number;
  severity_counts: Record<string, number>;
  systematic: boolean;
  top_categories: string[];
  recommended_disposition: Disposition;
}

export interface OverlayBox {
  label: string;
  score: number | null;
  bbox: [number, number, number, number];
}

export interface Overlay {
  asset_id: string;
  width: number;
  height: number;
  bboxes: OverlayBox[];
  heatmap_png: string | null;
  notes: string[];
}

export interface ModuleSummary {
  module: string;
  status: "ok" | "partial" | "unavailable" | "error";
  access_mode: string | null;
  checks_executed: string[];
  checks_unavailable: string[];
  confidence: number;
  notes: string[];
  limitations: string[];
}

export interface Coverage {
  generated_at: string;
  supported_attacks: string[];
  unsupported_attacks: string[];
  assumptions: string[];
  limitations: string[];
  access_mode: string | null;
}

export interface AuditRef {
  log_path: string;
  entries: number;
  chain_verified: boolean | null;
  first_bad_entry: number | null;
  notes: string[];
}

export interface Report {
  schema_version: string;
  run_id: string;
  created_at: string;
  tool_version: string;
  subject: Record<string, unknown>;
  access_mode: string;
  findings: Finding[];
  module_summaries: ModuleSummary[];
  source_risks: SourceRisk[];
  severity_counts: Record<string, number>;
  overall_disposition: Disposition;
  coverage: Coverage | null;
  audit: AuditRef | null;
}
