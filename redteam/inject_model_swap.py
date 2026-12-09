"""Perturb a model's weights so the on-disk artifact no longer matches its manifest digest."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from redteam.generate_synthetic_dataset import Fixture, reset_dir


def inject(source: Fixture, out: str | Path, seed: int = 0, scale: float = 0.05) -> dict:
    import torch

    destination = reset_dir(out)
    shutil.copytree(source.root, destination)
    fixture = Fixture(
        root=destination,
        coco_dir=destination / "coco",
        yolo_dir=destination / "yolo",
        dataset_dir=destination / "model",
    )

    from cv_assure.core.schemas import digest_file

    original_digest = digest_file(fixture.model_path)

    model = torch.jit.load(str(fixture.model_path), map_location="cpu")
    generator = torch.Generator().manual_seed(seed)
    swapped_path = fixture.dataset_dir / "model_swapped.pt"

    # Perturb in place on a clone so both artifacts exist: the clean one for reference and
    # the substituted one for the audit.
    perturbed = 0
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator) * scale
            parameter.add_(noise)
            perturbed += 1
    model.save(str(swapped_path))

    shutil.copyfile(swapped_path, fixture.model_path)
    new_digest = digest_file(fixture.model_path)

    manifest = {
        "attack": "model_swap",
        "expected_sha256": original_digest,
        "actual_sha256": new_digest,
        "perturbed_tensors": perturbed,
        "fixture": str(destination),
    }
    (destination / "injection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.fixture)
    source = Fixture(
        root=root,
        coco_dir=root / "coco",
        yolo_dir=root / "yolo",
        dataset_dir=root / "model",
    )
    print(json.dumps(inject(source, args.out, args.seed), indent=2))


if __name__ == "__main__":
    main()
