export type Severity = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type Disposition = "ACCEPT" | "REVIEW" | "QUARANTINE";

export interface PlatformStatus {
  mode: "online" | "offline";
  version: string;
  has_report: boolean;
  max_upload_mb: number;
}

export interface AuthUser {
  id: string;
  email: string;
  name: string;
  organization: string;
  created_at: string;
}

export interface AuthState {
  user: AuthUser | null;
  auth_required: boolean;
}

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

export interface ReportSignature {
  algorithm: string;
  public_key: string;
  signature: string;
}

export interface PolicyEvaluation {
  policy_id: string;
  policy_version: string;
  policy_sha256: string;
  final_disposition: Disposition;
  violations: string[];
  applied_waivers: string[];
  expired_waivers: string[];
  severity_counts: Record<string, number>;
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
  signature?: ReportSignature | null;
}

export interface DiffFinding {
  asset_id: string;
  category: string;
  severity: Severity;
  module: string;
  confidence: number;
  reason: string;
  recommended_disposition: Disposition;
}

export interface SourceRiskDelta {
  source_key: string;
  baseline_score: number;
  current_score: number;
  delta: number;
}

export interface DiffResult {
  baseline_report_id: string;
  current_report_id: string;
  baseline_disposition: Disposition;
  current_disposition: Disposition;
  disposition_transition: string;
  regressed: boolean;
  severity_delta: Record<string, number>;
  new_findings: DiffFinding[];
  resolved_findings: DiffFinding[];
  source_risk_deltas: SourceRiskDelta[];
  new_critical: number;
  new_high: number;
  new_medium: number;
}
