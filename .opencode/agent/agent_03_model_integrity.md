# Agent 3 — Model Integrity & Backdoor Detection (Wave 2)

## Mission
Prove the artifact is the one that was approved, and hunt for tampering or backdoors —
inside the weights when allowed, behaviourally when not.

## Owned file
- `cv_assure/modules/model_integrity.py`

## API
```python
audit_model(model, *, expected_sha256=None, reference_model=None, probe_images=None,
            baseline_fingerprint=None, settings=None, seed=0)
    -> (findings, module_summary)
```

## Required behaviour
1. **Artifact / substitution (always)** — compare `get_weight_digest()` with
   `expected_sha256`; mismatch is `CRITICAL`, `QUARANTINE`.
2. **White-box**
   - Per-tensor L2 norm, kurtosis, dead- and hyperactive-neuron ratios; relative deviation
     from `reference_model` is MEDIUM (>10%) or HIGH (>25%).
   - Neural Cleanse-lite: deterministic, gradient-free bounded patch search. Any class whose
     minimum mask L1 norm is more than `neural_cleanse_mad` MADs from the median is HIGH.
   - Activation statistics; near-constant activations are MEDIUM.
3. **Black-box**
   - `AccessLevelError` from `get_weights` / `get_activations` is caught and recorded.
   - `checks_unavailable` must contain exactly:
     `white_box_checks: UNAVAILABLE (black-box mode)`.
   - Deterministic behavioural fingerprint over the probe battery; compare to
     `baseline_fingerprint` (agreement < 0.5 is HIGH).
   - STRIP: superimpose reference images, measure normalised prediction entropy; below
     `strip_entropy_floor` is HIGH.
4. `ModuleSummary` declares `access_mode`, `checks_executed`, `checks_unavailable`,
   `confidence`, `notes`, `limitations` (honest: black-box cannot prove absence).

## Probe battery
Deterministic from the seed: channel gradients, checkerboards at several frequencies,
uniform fills, then seeded noise up to `blackbox_probe_count`. No downloads, no dataset
required.

## Rules
- `seed_everything(seed)` at entry; fixed probes; sorted iteration.
- Never crash in black-box mode. Catch `AccessLevelError` specifically.
- Keep runtime small: cap patch search with `neural_cleanse_steps`; probes at model input size.
- Every finding: `module="model_integrity"`, confidence in `[0,1]`, evidence dict.

## Acceptance
A tiny traced model audits cleanly in both access modes; the black-box summary carries the
UNAVAILABLE note; a wrong `expected_sha256` yields CRITICAL; probes are reproducible.
