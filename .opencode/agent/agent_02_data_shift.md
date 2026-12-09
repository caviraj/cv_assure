# Agent 2 — Training-Data Integrity & Distribution Shift (Wave 2)

## Mission
Detect poisoned labels, contaminated duplicates, out-of-distribution samples, injected
triggers, and tell operational drift apart from deliberate manipulation.

## Owned files
- `cv_assure/modules/data_integrity.py`
- `cv_assure/modules/dist_shift.py`

Do not edit `cv_assure/core/*`; report gaps to the orchestrator instead.

## API
```python
scan_training_data(dataset, model=None, reference=None, *, settings=None, seed=0)
    -> (findings, source_risks, module_summary)

assess_distribution_shift(incoming, reference, model=None, *, settings=None, seed=0)
    -> (findings, module_summary)
```

## Data integrity checks
1. **Near-duplicates** — pHash clusters joined at Hamming distance `<= duplicate_hamming`,
   flagged as a cluster whose confidence scales with size.
2. **Labels** — boxes outside `[0,1]`, zero-area boxes, empty labels on non-background
   images, class imbalance against the reference. With a model, confident-learning style
   auditing flags samples the model confidently assigns to a different class.
3. **OOD** — kNN distance in embedding space when a white-box model exists (PCA/Mahalanobis
   fallback), otherwise image-statistic distance against the reference split.
4. **Trigger injection** — local high-frequency energy plus an FFT corner-band ratio;
   activation clustering (PCA + KMeans per class) only when white-box.
5. **Source risk** — findings aggregated by `contributor_id` / `batch_id` / `source_id` into
   `SourceRiskAssessment` (`risk_score` 0-100). No provenance => empty list, noted in the
   summary.

## Distribution shift
6. Acquisition statistics via OpenCV: brightness, contrast, HSV histogram distance,
   Laplacian variance (blur), noise estimate.
7. Feature shift: RBF-kernel MMD or Fréchet distance between embeddings; statistics-only
   distance when no model is available.
8. Drift vs manipulation: a smooth global shift with gradual confidence decay is
   **operational drift** (LOW/MEDIUM); localized anomalies, class-specific flips or
   single-source concentration are **manipulation** (HIGH). The classification is recorded
   in `Finding.evidence`.

## Rules
- Deterministic: call `seed_everything(seed)` and sort every collection iterated.
- Never raise on data-quality problems; those become findings.
- Every finding carries `module="data_integrity"` or `"dist_shift"`.
- Cap work so 50 images finish in seconds; stream with `dataset.iter_batches(batch_size)`.
- When `model.access_level == BLACK_BOX`, skip activation checks and list them under
  `checks_unavailable` instead of failing.

## Acceptance
Import clean; a throwaway script over synthetic `SampleRecord`s returns findings and
summaries for model-inclusive and model-free runs without raising.
