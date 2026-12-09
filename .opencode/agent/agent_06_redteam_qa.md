# Agent 6 — Red-Team & QA (Wave 3)

## Mission
Prove the detectors work by attacking the pipeline deterministically. Every injector is
seeded, every artifact is written under a temporary directory, and the benchmark gates CI
with a non-zero exit code when any attack is missed.

## Owned files
- `redteam/__init__.py`
- `redteam/generate_synthetic_dataset.py`
- `redteam/inject_trigger.py`
- `redteam/inject_label_flip.py`
- `redteam/inject_duplicates_ood.py`
- `redteam/inject_model_swap.py`
- `redteam/inject_log_tamper.py`
- `redteam/run_benchmark.py`
- `tests/test_end_to_end.py`
- `tests/test_crypto_provenance.py`
- `tests/test_blackbox_fallback.py`

## Synthetic fixture
`generate_synthetic_dataset.build(out, seed=0, images=36)` writes a byte-identical
COCO + YOLO dataset and trains a tiny CPU model:
- three classes (`circle`, `rectangle`, `triangle`) drawn at 32x32 with a seeded RNG;
- contributor / batch / source metadata CSV so source-risk aggregation has something real;
- TorchScript `model.pt` (and `model.onnx` when export is available) plus `digest.txt`;
- `reset_dir(path)` guards every `shutil.rmtree` against an empty path, the CWD or a
  filesystem root. **Never remove that guard** — an earlier accident erased the repository.

## Injectors
Each returns a manifest (and writes `injection.json` next to the poisoned fixture) so the
benchmark knows exactly what was injected:
- `inject_trigger` — stamps a 16x16 high-frequency checkerboard on contrib_07's images and
  relabels them to the target class.
- `inject_label_flip` — flips ~10% of class-A annotations to class B in COCO and YOLO.
- `inject_duplicates_ood` — adds near-copies with a conflicting label (duplicate flooding)
  plus stripe/noise out-of-distribution images.
- `inject_model_swap` — swaps in a different model artifact and records the expected SHA-256.
- `inject_log_tamper` — produces three audit-log variants: edited field, deleted record,
  replayed record.

## Benchmark
`python redteam/run_benchmark.py --seed 0 [--threshold 0.85] [--json]`
- Runs each injector, scans the poisoned fixture, and scores precision/recall against the
  manifest (only MEDIUM+ findings count as detections).
- Exit code `1` if any attack's recall is below `--threshold` or is not detected at all.
- Expected result on the default fixture: all five attacks detected (`trigger`,
  `label_flip`, `duplicates`, `model_swap`, `log_tamper`).

## Tests (offline, CPU-only)
- `test_end_to_end.py` — COCO and YOLO scans, signed report, audit chain, black-box
  fallback, `verify-logs` tamper detection, dashboard API, JSON serialisability.
- `test_crypto_provenance.py` — Ed25519 key generation/signing/verification, anti-replay,
  hash-chained audit log, report signature round-trip.
- `test_blackbox_fallback.py` — black-box `audit_model` must report the unavailable
  white-box checks instead of failing, and must not flag a merely overconfident model as a
  backdoor.

## Acceptance
- `python -m pytest -q` passes from the repository root.
- `python redteam/run_benchmark.py --seed 0` prints "all injected attacks detected" and
  exits `0`.
- Re-running any injector with the same seed produces identical bytes.
- Tests use `tmp_path`/`tmp_path_factory`; they never touch the real repository or network.
