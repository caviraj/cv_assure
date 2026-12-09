# Agent 4 — Inference Provenance & Tamper-Evident Governance (Wave 2)

## Mission
Make every inference and every administrative action attributable and tamper-evident, and
assemble the signed assurance report.

## Owned files
- `cv_assure/modules/provenance.py`
- `cv_assure/modules/governance.py`

## Crypto constraints
- Ed25519 only, via `cryptography.hazmat.primitives.asymmetric.ed25519`. `PyNaCl` is not
  installed and must not be used.
- All signed/hashed bytes go through `schemas.canonical_json` / `digest_bytes`.
- Keys never leave disk; no network, no telemetry, no key escrow.

## provenance.py
```python
generate_keypair(private_path, public_path=None) -> (pem_bytes, public_key_b64)
load_private_key(path)
load_public_key(source)                 # path | b64 | raw bytes | PEM
public_key_b64(public_key) -> str       # raw 32 bytes, base64
sign_inference_record(image_bytes, model_sha256, config_dict, output_payload,
                      sequence_id, prev_record_hash, private_key) -> InferenceEnvelope
verify_inference_chain(records, public_key) -> list[Finding]
```
`sign_inference_record` hashes the image, canonical config and canonical output, adds a UTC
timestamp, a `secrets` nonce, the previous record hash and an Ed25519 signature over
`envelope.signable_bytes()`.

`verify_inference_chain` checks, per record: signature validity, strictly increasing
`sequence_id`, `prev_record_hash` equal to the previous `record_hash()` (GENESIS for the
first), duplicate nonces, and payload-vs-hash consistency. Every violation is
`CRITICAL`/`QUARANTINE`; tampered input never raises.

## governance.py
```python
class AuditLogger:
    __init__(path, private_key=None, public_key_b64=None)
    append(action, payload) -> AuditEntry      # canonical JSONL, fsync
    verify() -> list[Finding]
    entries: list[AuditEntry]

verify_audit_log(path, public_key=None) -> list[Finding]

class AssuranceReportBuilder:
    __init__(*, subject, access_mode, audit_path=None)
    add_findings / add_module_summary / add_source_risks
    coverage() -> CoverageStatement
    build(run_id=None) -> AssuranceReport
    sign(report, private_key) -> AssuranceReport
```

Audit verification detects: byte edits, non-canonical lines, deleted/reordered lines,
entry-id discontinuity, broken hash chain, bad signature, wrong signer, and tail truncation
(via a signed `<log>.head` anchor). Findings name the first bad entry.

Report disposition: any HIGH/CRITICAL => QUARANTINE, any MEDIUM => REVIEW, else ACCEPT.
The builder always attaches a CoverageStatement with honest supported/unsupported attacks,
assumptions and limitations, and calls `recount()`. `sign()` covers the canonical report
body excluding `signature`.

## Acceptance
Clean chains and logs verify with no findings; a one-byte edit, a deleted middle record, a
replay, a truncated tail and a corrupted signature are each caught.
