# cv-assure v2.0 — evaluator demo (5 minutes, fully offline)

Run every command from the repository root in **one** PowerShell terminal.
Everything below is local: no internet, no CDN, no model downloads.

The story: *inject a real backdoor → policy quarantine → atomic clean export →
tamper-evident audit → analyst dashboard.*

---

## 0. Setup (self-contained under `demo_run\`)

```powershell
$env:CV_ASSURE_AUDIT_LOG_PATH   = "demo_run\audit.jsonl"
$env:CV_ASSURE_KEY_PATH         = "demo_run\keys\ed25519.pem"
$env:CV_ASSURE_PUBLIC_KEY_PATH  = "demo_run\keys\ed25519.pub"

if (Test-Path demo_run) { Remove-Item -Recurse -Force demo_run }
```

`demo_run/` and `keys/` are git-ignored, so the repo stays clean.

---

## 1. Build a clean fixture and inject a backdoor

```powershell
python -m redteam.generate_synthetic_dataset --out demo_run\fixture --seed 0 --images 36
python -m redteam.inject_trigger --fixture demo_run\fixture --out demo_run\poisoned --seed 0
```

Expected (deterministic): a 16×16 checkerboard trigger is stamped on **one**
image from `contrib_07` and flipped to the target class.

```text
"poisoned": ["img_0032"]
"ratio": 0.0833            # 8.3% of the target contributor (PRD §8.2)
"dataset_ratio": 0.0278
```

---

## 2. Scan under policy + export dossier and SARIF

```powershell
python -m cv_assure.cli scan `
  --dataset demo_run\poisoned\coco\ann.json --format coco `
  --metadata demo_run\poisoned\coco\metadata.csv `
  --model demo_run\poisoned\model\model.pt `
  --out demo_run\report.json `
  --policy policies\default_strict.yaml `
  --html-out demo_run\dossier.html `
  --sarif-out demo_run\report.sarif
```

Expected: **QUARANTINE**, exit code **2** (the policy blocks HIGH findings).

```text
disposition: QUARANTINE
severity: CRITICAL=0  HIGH=2  MEDIUM=3  LOW=1
findings: 6
report:   demo_run\report.json
html dossier: demo_run\dossier.html
sarif:    demo_run\report.sarif
```

Talking points:

- The report is Ed25519-signed and the policy result is inside the signed body
  (`subject.policy_evaluation`), including `policy_sha256`.
- `demo_run\dossier.html` is one self-contained file: open it directly, **Print →
  Save as PDF**. It references **zero** `http://` / `https://` URLs.
- `demo_run\report.sarif` is valid SARIF 2.1.0 for CI ingestion.

---

## 3. Remediate atomically

```powershell
python -m cv_assure.cli remediate `
  --dataset demo_run\poisoned\coco\ann.json --format coco `
  --report demo_run\report.json `
  --out demo_run\clean `
  --metadata demo_run\poisoned\coco\metadata.csv `
  --key demo_run\keys\ed25519.pem
```

Expected: the quarantined image is excluded, the COCO file is **re-indexed** (no
dangling `image_id`s), and the manifest is signed.

```text
original=36 clean=35 removed=1
clean_dataset_sha256: 3d373b8e...
manifest: signed
audit entry: 1
```

`demo_run\clean\remediation_manifest.json` records the removed asset, the source
report id, the enforced `policy_sha256`, the clean-tree digest, and the signature.

---

## 4. Verify the audit chain — intact vs tampered

Intact chain:

```powershell
python -m cv_assure.cli verify-logs `
  --logs demo_run\audit.jsonl --pubkey demo_run\keys\ed25519.pub
```

```text
demo_run\audit.jsonl: chain intact      # exit 0
```

Now tamper with a copy (edit one payload field, leaving the signature in place):

```powershell
python -c "import json; from pathlib import Path; src=Path('demo_run/audit.jsonl'); dst=Path('demo_run/audit_tampered.jsonl'); lines=src.read_text(encoding='utf-8').splitlines(); e=json.loads(lines[0]); e['payload']=dict(e.get('payload') or {}, tampered=True); lines[0]=json.dumps(e); dst.write_text('\n'.join(lines)+'\n', encoding='utf-8')"

python -m cv_assure.cli verify-logs `
  --logs demo_run\audit_tampered.jsonl --pubkey demo_run\keys\ed25519.pub
```

```text
[CRITICAL] audit:0: entry 0 content does not match its entry_hash
[CRITICAL] audit:0: line 1 is not the canonical serialization of entry 0
[CRITICAL] audit:0: entry 0 signature is invalid (InvalidSignature)
[CRITICAL] audit:1: line 2 is not the canonical serialization of entry 1
# exit 2
```

This is the key moment: the scan **and** the remediation are on the same chain,
and any edit is detected cryptographically.

---

## 5. Analyst dashboard (offline)

```powershell
python -m cv_assure.cli serve --report demo_run\report.json --port 8011
```

Open `http://127.0.0.1:8011` (loopback only). Show the verdict seal, severity
counts, module health, source risk, findings, and the audit-chain status.
Press `Ctrl+C` to stop the server.

---

## Optional extras

```powershell
# Validate a policy pack (exit 0 = usable, 2 = schema error / expired waiver)
python -m cv_assure.cli validate-policy --policy policies\default_strict.yaml

# Regression gate: compare two reports (exit 0/1/2)
python -m cv_assure.cli diff `
  --baseline demo_run\report.json --current demo_run\report.json `
  --out demo_run\diff.json
```

---

## What each step proves

| Step | Demonstrates |
| --- | --- |
| `scan --policy` | declarative policy-as-code gate, signed report, offline HTML + SARIF |
| `remediate` | non-destructive, atomic, re-indexed clean dataset + signed manifest |
| `verify-logs` | tamper-evident hash chain + Ed25519 signatures, intact vs tampered |
| `serve` | 100% offline analyst dashboard (no CDN, no network) |
| `diff` | multi-run regression gate for air-gapped CI/CD |

All artifacts land in `demo_run/`, which is git-ignored and reproducible from
this document alone.
