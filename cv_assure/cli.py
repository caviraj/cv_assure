"""``cv-assure`` — headless entry point.

Exit codes are part of the contract: 0 ACCEPT, 1 REVIEW, 2 QUARANTINE.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

import typer

from cv_assure.core.config import get_settings, seed_everything
from cv_assure.core.datasets import DatasetError, load_dataset
from cv_assure.core.models import ModelError, ModelWrapper
from cv_assure.core.schemas import (
    AccessLevel,
    AssuranceReport,
    Disposition,
    Finding,
    ModuleSummary,
    Severity,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Offline computer-vision security and assurance.",
)

EXIT_ACCEPT, EXIT_REVIEW, EXIT_QUARANTINE = 0, 1, 2
_EXIT_BY_DISPOSITION = {
    Disposition.ACCEPT: EXIT_ACCEPT,
    Disposition.REVIEW: EXIT_REVIEW,
    Disposition.QUARANTINE: EXIT_QUARANTINE,
}


def _echo(text: str, err: bool = False) -> None:
    typer.echo(text, err=err)


def _merge_summaries(summaries: list[ModuleSummary]) -> list[ModuleSummary]:
    order = {"error": 0, "unavailable": 1, "partial": 2, "ok": 3}
    return sorted(summaries, key=lambda s: (order.get(s.status, 9), s.module))


def _split_reference(samples):
    """Deterministic 50/50 split: first half is the reference, second half is incoming."""
    midpoint = max(1, len(samples) // 2)
    return samples[:midpoint], samples[midpoint:]


def _subset(dataset, samples):
    """A view of one dataset restricted to ``samples``, keeping paths and class names."""
    from dataclasses import replace

    return replace(dataset, samples=list(samples))


def _load_keypair(private_path: Path, public_path: Path | None):
    from cv_assure.modules.provenance import generate_keypair, load_private_key, public_key_b64

    if not private_path.is_file():
        generate_keypair(private_path, public_path)
        _echo(f"generated new Ed25519 keypair at {private_path}")
    key = load_private_key(private_path)
    return key, public_key_b64(key.public_key())


@app.command()
def scan(
    dataset: Path = typer.Option(..., "--dataset", help="COCO .json or YOLO data.yaml"),
    fmt: str = typer.Option("coco", "--format", help="coco | yolo"),
    model: Optional[Path] = typer.Option(None, "--model", help=".pt/.pth/.onnx artifact"),
    model_sha256: Optional[str] = typer.Option(
        None, "--model-sha256", help="expected SHA-256 from a reference manifest"
    ),
    out: Path = typer.Option(Path("report.json"), "--out", help="report destination"),
    logs: Optional[Path] = typer.Option(None, "--logs", help="audit log (.jsonl)"),
    metadata_csv: Optional[Path] = typer.Option(None, "--metadata", help="image_id,contributor_id,..."),
    black_box: bool = typer.Option(False, "--black-box", help="treat the model as opaque"),
    reference: Optional[Path] = typer.Option(None, "--reference", help="clean reference dataset"),
    key: Optional[Path] = typer.Option(None, "--key", help="Ed25519 private key (PEM)"),
    seed: int = typer.Option(0, "--seed", help="deterministic seed"),
    policy: Optional[Path] = typer.Option(
        None, "--policy", help="policy pack (YAML/JSON) to enforce"
    ),
    html_out: Optional[Path] = typer.Option(
        None, "--html-out", help="write a self-contained HTML dossier"
    ),
    sarif_out: Optional[Path] = typer.Option(
        None, "--sarif-out", help="write a SARIF 2.1.0 report"
    ),
) -> None:
    """Scan a dataset (and optionally a model) and write an assurance report."""
    settings = get_settings()
    seed_everything(seed)
    run_id = uuid.uuid4().hex[:12]

    try:
        loaded = load_dataset(dataset, fmt, metadata_csv=metadata_csv)
    except DatasetError as exc:
        _echo(f"dataset error: {exc}", err=True)
        raise typer.Exit(code=EXIT_QUARANTINE)

    _echo(
        f"dataset: {len(loaded)} samples, {len(loaded.class_names)} classes, "
        f"{len(loaded.issues)} issues"
    )

    policy_config = None
    if policy is not None:
        from cv_assure.modules.policy import PolicyError, load_policy

        try:
            policy_config = load_policy(policy)
        except PolicyError as exc:
            _echo(f"policy error: {exc}", err=True)
            raise typer.Exit(code=EXIT_QUARANTINE)

    wrapper: ModelWrapper | None = None
    if model is not None:
        try:
            wrapper = ModelWrapper.load(
                model, access_level="black_box" if black_box else "white_box"
            )
        except ModelError as exc:
            _echo(f"model error: {exc}", err=True)
            raise typer.Exit(code=EXIT_QUARANTINE)

    from cv_assure.modules.data_integrity import scan_training_data
    from cv_assure.modules.dist_shift import assess_distribution_shift
    from cv_assure.modules.governance import AssuranceReportBuilder, AuditLogger
    from cv_assure.modules.model_integrity import audit_model

    findings: list[Finding] = []
    summaries: list[ModuleSummary] = []
    source_risks = []

    ref_loaded = load_dataset(reference, fmt) if reference else None
    if ref_loaded is not None:
        ref_samples = ref_loaded.samples
        incoming = loaded.samples
    else:
        ref_samples, incoming = _split_reference(loaded.samples)

    try:
        data_findings, source_risks, data_summary = scan_training_data(
            loaded, wrapper, ref_loaded, settings=settings, seed=seed
        )
        findings.extend(data_findings)
        summaries.append(data_summary)
    except Exception as exc:  # a module crashing must not lose the rest of the audit
        summaries.append(
            ModuleSummary(module="data_integrity", status="error", notes=[repr(exc)])
        )

    try:
        shift_findings, shift_summary = assess_distribution_shift(
            _subset(loaded, incoming),
            _subset(loaded, ref_samples),
            wrapper,
            settings=settings,
            seed=seed,
        )
        findings.extend(shift_findings)
        summaries.append(shift_summary)
    except Exception as exc:
        summaries.append(
            ModuleSummary(module="dist_shift", status="error", notes=[repr(exc)])
        )

    if wrapper is not None:
        try:
            model_findings, model_summary = audit_model(
                wrapper,
                expected_sha256=model_sha256,
                settings=settings,
                seed=seed,
            )
            findings.extend(model_findings)
            summaries.append(model_summary)
        except Exception as exc:
            summaries.append(
                ModuleSummary(module="model_integrity", status="error", notes=[repr(exc)])
            )

    audit_path = Path(logs) if logs else settings.audit_log_path
    key_path = Path(key) if key else settings.key_path
    private_key, pub_b64 = _load_keypair(key_path, settings.public_key_path)

    logger = AuditLogger(audit_path, private_key=private_key, public_key_b64=pub_b64)
    logger.append(
        "scan",
        {
            "run_id": run_id,
            "dataset": str(dataset),
            "model": str(model) if model else None,
        },
    )

    subject = {
        "dataset": {
            "format": loaded.fmt,
            "root": str(loaded.root),
            "annotation_path": str(loaded.annotation_path) if loaded.annotation_path else None,
            "samples": len(loaded.samples),
            "classes": loaded.class_names[:64],
            "has_provenance": any(s.has_provenance for s in loaded.samples),
            "issues": loaded.issues[:50],
        },
        "model": None
        if wrapper is None
        else {
            "path": str(wrapper.path),
            "format": wrapper.fmt,
            "sha256": wrapper.get_weight_digest(),
            "access_mode": wrapper.access_mode,
        },
        "seed": seed,
    }

    # ``build`` verifies the audit log and folds any chain findings into the report itself.
    builder = AssuranceReportBuilder(
        subject=subject,
        access_mode=wrapper.access_level if wrapper else AccessLevel.WHITE_BOX,
        audit_path=str(audit_path),
        policy=policy_config,
    )
    builder.add_findings(findings)
    for summary in _merge_summaries(summaries):
        builder.add_module_summary(summary)
    builder.add_source_risks(source_risks)

    report = builder.build(run_id=run_id)
    try:
        report = builder.sign(report, private_key)
    except Exception as exc:  # signing failure is itself a finding
        report.findings.append(
            Finding(
                asset_id="report",
                category="provenance.signing",
                severity=Severity.HIGH,
                confidence=1.0,
                reason=f"report could not be signed: {exc}",
                module="governance",
                recommended_disposition=Disposition.REVIEW,
            )
        )
        report.recount()

    report.save(out)
    if html_out is not None:
        from cv_assure.modules.exporters import render_html_report

        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(render_html_report(report, loaded), encoding="utf-8")
    if sarif_out is not None:
        from cv_assure.modules.exporters import render_sarif_report

        sarif_out.parent.mkdir(parents=True, exist_ok=True)
        sarif_out.write_text(
            json.dumps(render_sarif_report(report), indent=2), encoding="utf-8"
        )
    print_summary(report)
    _echo(f"report: {out}")
    if html_out is not None:
        _echo(f"html dossier: {html_out}")
    if sarif_out is not None:
        _echo(f"sarif: {sarif_out}")
    _echo(f"public key: {pub_b64[:16]}...")
    if wrapper is not None:
        wrapper.close()
    raise typer.Exit(code=_EXIT_BY_DISPOSITION[report.overall_disposition])


def print_summary(report: AssuranceReport) -> None:
    counts = report.severity_counts or {}
    _echo("")
    _echo(
        f"disposition: {report.overall_disposition.value}   "
        f"access: {report.access_mode.value}"
    )
    _echo(
        "severity: "
        + "  ".join(
            f"{k}={counts.get(k, 0)}" for k in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
        )
    )
    for summary in report.module_summaries:
        unavailable = (
            f" ({len(summary.checks_unavailable)} unavailable)"
            if summary.checks_unavailable
            else ""
        )
        _echo(f"  {summary.module:<18} {summary.status:<12}{unavailable}")
    _echo(
        f"findings: {len(report.findings)}  "
        f"audit entries: {report.audit.entries if report.audit else 'n/a'}"
    )


@app.command("verify-logs")
def verify_logs(
    logs: Optional[Path] = typer.Option(None, "--logs", help="audit log (.jsonl)"),
    pubkey: Optional[Path] = typer.Option(None, "--pubkey", help="public key (PEM or base64)"),
) -> None:
    """Verify the tamper-evident audit log."""
    settings = get_settings()
    from cv_assure.modules.governance import verify_audit_log

    path = Path(logs) if logs else settings.audit_log_path
    if not path.is_file():
        _echo(f"audit log not found: {path}", err=True)
        raise typer.Exit(code=EXIT_QUARANTINE)

    key = str(pubkey) if pubkey else None
    try:
        findings = verify_audit_log(path, key)
    except Exception as exc:
        _echo(f"verification failed: {exc}", err=True)
        raise typer.Exit(code=EXIT_QUARANTINE)

    if not findings:
        _echo(f"{path}: chain intact")
        raise typer.Exit(code=EXIT_ACCEPT)

    for finding in findings:
        _echo(f"[{finding.severity.value}] {finding.asset_id}: {finding.reason}")
    raise typer.Exit(code=EXIT_QUARANTINE)


@app.command()
def serve(
    report: Path = typer.Option(Path("report.json"), "--report", help="report to display"),
    port: int = typer.Option(8000, "--port"),
    host: str = typer.Option("127.0.0.1", "--host", help="localhost only by default"),
) -> None:
    """Serve the analyst dashboard from a report."""
    public_mode = os.environ.get("CV_ASSURE_PUBLIC_MODE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if not public_mode:
        if not Path(report).is_file():
            _echo(f"report not found: {report}", err=True)
            raise typer.Exit(code=EXIT_QUARANTINE)
        if host not in ("127.0.0.1", "localhost", "::1"):
            _echo("refusing to bind a non-loopback address", err=True)
            raise typer.Exit(code=EXIT_QUARANTINE)

    if Path(report).is_file():
        os.environ["CV_ASSURE_REPORT"] = str(Path(report).resolve())
    import uvicorn

    _echo(f"dashboard: http://{host}:{port}")
    uvicorn.run("backend.main:app", host=host, port=port, log_level="warning")


@app.command("validate-policy")
def validate_policy(
    policy: Path = typer.Option(..., "--policy", help="policy pack (YAML/JSON)"),
) -> None:
    """Validate a policy pack; exit 2 on a schema error or an expired waiver."""
    from cv_assure.modules.policy import PolicyError, validate_policy as _validate

    try:
        config, problems = _validate(policy)
    except PolicyError as exc:
        _echo(f"invalid policy: {exc}", err=True)
        raise typer.Exit(code=EXIT_QUARANTINE)

    _echo(
        f"policy: {config.policy_id} v{config.version} "
        f"sha256={config.sha256()[:16]}..."
    )
    _echo(
        f"budgets: critical<={config.max_critical} high<={config.max_high} "
        f"medium<={config.max_medium} source_risk<={config.max_source_risk_score:.1f}"
    )
    _echo(
        f"blocked categories: {len(config.blocked_categories)}  "
        f"required modules: {', '.join(config.required_modules) or 'none'}  "
        f"fail_closed={config.fail_closed}"
    )
    if problems:
        for problem in problems:
            _echo(f"[INVALID] {problem}", err=True)
        raise typer.Exit(code=EXIT_QUARANTINE)
    _echo("policy valid; no expired or malformed waivers")
    raise typer.Exit(code=EXIT_ACCEPT)


@app.command("remediate")
def remediate(
    dataset: Path = typer.Option(..., "--dataset", help="COCO .json or YOLO data.yaml"),
    fmt: str = typer.Option("coco", "--format", help="coco | yolo"),
    report: Path = typer.Option(..., "--report", help="assurance report to apply"),
    out: Path = typer.Option(..., "--out", help="clean dataset destination"),
    exclude_source: Optional[list[str]] = typer.Option(
        None, "--exclude-source", help="drop every asset from this source (repeatable)"
    ),
    hardlink: bool = typer.Option(False, "--hardlink", help="hardlink instead of copy"),
    key: Optional[Path] = typer.Option(None, "--key", help="sign the manifest"),
    metadata_csv: Optional[Path] = typer.Option(None, "--metadata", help="provenance CSV"),
) -> None:
    """Export a clean COCO/YOLO dataset, excluding quarantined assets and sources."""
    from cv_assure.core.datasets import DatasetError, load_dataset
    from cv_assure.core.schemas import AssuranceReport
    from cv_assure.modules.remediation import export_clean_dataset

    try:
        loaded = load_dataset(dataset, fmt, metadata_csv=metadata_csv)
        loaded_report = AssuranceReport.load(report)
        private_key = None
        if key is not None:
            from cv_assure.modules.provenance import load_private_key

            private_key = load_private_key(key)
        manifest = export_clean_dataset(
            loaded,
            loaded_report,
            out,
            exclude_sources=list(exclude_source) if exclude_source else None,
            link_mode="hardlink" if hardlink else "copy",
            private_key=private_key,
        )
    except (DatasetError, OSError, ValueError) as exc:
        _echo(f"remediation error: {exc}", err=True)
        raise typer.Exit(code=EXIT_QUARANTINE)

    _echo(f"clean dataset: {manifest['output_dir']}")
    _echo(
        f"original={manifest['original_count']} clean={manifest['clean_count']} "
        f"removed={len(manifest['removed_asset_ids'])}"
    )
    _echo(f"clean_dataset_sha256: {manifest['clean_dataset_sha256']}")
    if manifest.get("signature_ed25519"):
        _echo("manifest: signed")
    if manifest.get("audit_entry_id") is not None:
        _echo(f"audit entry: {manifest['audit_entry_id']}")
    raise typer.Exit(code=EXIT_ACCEPT)


@app.command("diff")
def diff(
    baseline: Path = typer.Option(..., "--baseline", help="earlier report"),
    current: Path = typer.Option(..., "--current", help="new report"),
    out: Optional[Path] = typer.Option(None, "--out", help="write the diff as JSON"),
) -> None:
    """Compare two reports and gate on regressions."""
    from cv_assure.core.schemas import AssuranceReport
    from cv_assure.modules.diff import diff_exit_code, diff_reports, write_diff

    try:
        result = diff_reports(
            AssuranceReport.load(baseline), AssuranceReport.load(current)
        )
    except Exception as exc:  # noqa: BLE001 - a bad report is a client error
        _echo(f"diff error: {exc}", err=True)
        raise typer.Exit(code=EXIT_QUARANTINE)

    if out is not None:
        write_diff(result, out)

    _echo(
        f"disposition: {result['disposition_transition']}  "
        f"regressed={result['regressed']}"
    )
    _echo(
        f"new findings: {len(result['new_findings'])}  "
        f"resolved: {len(result['resolved_findings'])}"
    )
    for finding in result["new_findings"][:12]:
        _echo(
            f"  [{finding['severity']}] {finding['asset_id']} :: "
            f"{finding['category']}"
        )
    delta = result["severity_delta"]
    _echo("severity delta: " + "  ".join(f"{key}={value:+d}" for key, value in delta.items()))
    if out is not None:
        _echo(f"diff: {out}")
    raise typer.Exit(code=diff_exit_code(result))


@app.command()
def version() -> None:
    from cv_assure import __version__

    _echo(__version__)


def main() -> None:  # pragma: no cover - console_script shim
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
