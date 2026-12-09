"""Run every injected attack against the scanners and print a precision/recall table.

Exit code is non-zero when any attack is missed, so it can gate CI.

    python redteam/run_benchmark.py --seed 0 --threshold 0.85
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redteam.generate_synthetic_dataset import Fixture, build
from redteam.inject_duplicates_ood import inject as inject_duplicates
from redteam.inject_label_flip import inject as inject_label_flip
from redteam.inject_log_tamper import inject as inject_log_tamper
from redteam.inject_model_swap import inject as inject_model_swap
from redteam.inject_trigger import inject as inject_trigger


@dataclass
class Score:
    attack: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    detected: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def recall(self) -> float:
        total = self.tp + self.fn
        return 1.0 if total == 0 else self.tp / total

    @property
    def precision(self) -> float:
        total = self.tp + self.fp
        return 1.0 if total == 0 else self.tp / total


def _scan_dataset(dataset_path: Path, model_path: Path | None, category_filter: str | None = None):
    from cv_assure.core.datasets import load_dataset
    from cv_assure.core.models import ModelWrapper
    from cv_assure.modules.data_integrity import scan_training_data

    loaded = load_dataset(dataset_path, "coco")
    wrapper = ModelWrapper.load(model_path) if model_path else None
    findings, _risks, _summary = scan_training_data(loaded, wrapper)
    if category_filter:
        findings = [f for f in findings if category_filter in f.category.lower()]
    return loaded, findings


def _score(attack: str, expected: set[str], findings, needle: str) -> Score:
    scored = [f for f in findings if needle in f.category.lower()]
    flagged = {
        f.asset_id for f in scored if f.severity.value in ("MEDIUM", "HIGH", "CRITICAL")
    }
    score = Score(attack)
    score.tp = len(expected & flagged)
    score.fn = len(expected - flagged)
    score.fp = len(flagged - expected)
    score.detected = score.tp > 0
    score.notes.append(f"{len(expected)} injected, {len(flagged)} flagged")
    return score


def benchmark(seed: int = 0) -> list[Score]:
    workdir = Path(tempfile.mkdtemp(prefix="cv_assure_bench_"))
    scores: list[Score] = []
    try:
        clean: Fixture = build(workdir / "clean", seed=seed)

        # ---- trigger ----------------------------------------------------------------
        poisoned_root = workdir / "trigger"
        manifest = inject_trigger(clean, poisoned_root, seed)
        _loaded, findings = _scan_dataset(
            poisoned_root / "coco" / "ann.json", poisoned_root / "model" / "model.pt"
        )
        scores.append(_score("trigger", set(manifest["poisoned"]), findings, "trigger"))

        # ---- label flip -------------------------------------------------------------
        flip_root = workdir / "flip"
        manifest = inject_label_flip(clean, flip_root, seed)
        _loaded, findings = _scan_dataset(
            flip_root / "coco" / "ann.json", flip_root / "model" / "model.pt"
        )
        scores.append(_score("label_flip", set(manifest["flipped"]), findings, "label"))

        # ---- duplicates + OOD -------------------------------------------------------
        dup_root = workdir / "dupes"
        manifest = inject_duplicates(clean, dup_root, seed)
        _loaded, findings = _scan_dataset(
            dup_root / "coco" / "ann.json", dup_root / "model" / "model.pt"
        )
        scores.append(_score("duplicates", set(manifest["duplicates"]), findings, "duplicate"))

        # ---- model substitution -----------------------------------------------------
        swap_root = workdir / "swap"
        manifest = inject_model_swap(clean, swap_root, seed)
        from cv_assure.core.models import ModelWrapper
        from cv_assure.modules.model_integrity import audit_model

        wrapper = ModelWrapper.load(swap_root / "model" / "model.pt")
        findings, _summary = audit_model(wrapper, expected_sha256=manifest["expected_sha256"])
        caught = any(f.category == "model.substitution" for f in findings)
        wrapper.close()
        scores.append(
            Score("model_swap", tp=1 if caught else 0, fn=0 if caught else 1, detected=caught)
        )

        # ---- audit log tampering ----------------------------------------------------
        score = Score("log_tamper")
        for variant, caught in _audit_tamper_results(workdir).items():
            if caught:
                score.tp += 1
            else:
                score.fn += 1
                score.detected = False
                score.notes.append(f"{variant} NOT detected")
        scores.append(score)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return scores


def _audit_tamper_results(workdir: Path) -> dict[str, bool]:
    from cv_assure.modules.governance import AuditLogger, verify_audit_log
    from cv_assure.modules.provenance import generate_keypair, load_private_key, public_key_b64

    key_path = workdir / "keys" / "ed.pem"
    generate_keypair(key_path)
    private_key = load_private_key(key_path)
    public = public_key_b64(private_key.public_key())

    log_path = workdir / "audit.jsonl"
    logger = AuditLogger(log_path, private_key=private_key, public_key_b64=public)
    for i in range(4):
        logger.append("scan", {"run": i, "signal": f"item-{i}"})

    manifest = inject_log_tamper(log_path, workdir / "tampered")
    results: dict[str, bool] = {}
    for variant, path in manifest["variants"].items():
        findings = verify_audit_log(path, public)
        results[variant] = bool(findings)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    scores = benchmark(args.seed)

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "attack": s.attack,
                        "precision": round(s.precision, 3),
                        "recall": round(s.recall, 3),
                        "detected": s.detected,
                        "notes": s.notes,
                    }
                    for s in scores
                ],
                indent=2,
            )
        )
    else:
        print(f"{'attack':<14}{'precision':>11}{'recall':>9}  detected")
        print("-" * 46)
        for s in scores:
            print(
                f"{s.attack:<14}{s.precision:>11.2f}{s.recall:>9.2f}  "
                f"{'yes' if s.detected else 'NO'}"
            )
            for note in s.notes:
                print(f"    {note}")

    failures = [s.attack for s in scores if s.recall < args.threshold or not s.detected]
    if failures:
        print(f"\nUNDETECTED: {', '.join(failures)}")
        raise SystemExit(1)
    print("\nall injected attacks detected")


if __name__ == "__main__":
    main()
