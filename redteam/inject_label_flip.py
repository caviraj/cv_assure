"""Systematically flip 10% of Class A labels to Class B, in COCO and YOLO."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from redteam.generate_synthetic_dataset import Fixture, reset_dir

SOURCE_CLASS = 0
TARGET_CLASS = 1
FLIP_RATIO = 0.10


def inject(source: Fixture, out: str | Path, seed: int = 0) -> dict:
    del seed
    destination = reset_dir(out)
    shutil.copytree(source.root, destination)
    fixture = Fixture(
        root=destination,
        coco_dir=destination / "coco",
        yolo_dir=destination / "yolo",
        dataset_dir=destination / "model",
    )

    bundle = json.loads(fixture.annotation.read_text(encoding="utf-8"))
    candidates = [a for a in bundle["annotations"] if a["category_id"] == SOURCE_CLASS + 1]
    flips = max(1, int(round(len(candidates) * FLIP_RATIO)))
    chosen = candidates[:: max(1, len(candidates) // flips)][:flips]

    flipped_ids: list[str] = []
    for annotation in chosen:
        annotation["category_id"] = TARGET_CLASS + 1
        image = bundle["images"][annotation["image_id"] - 1]
        flipped_ids.append(Path(image["file_name"]).stem)

    fixture.annotation.write_text(json.dumps(bundle, indent=1), encoding="utf-8")

    # Keep the YOLO copy consistent: same flip, one file per image.
    for stem in flipped_ids:
        label_path = fixture.yolo_dir / "labels" / f"{stem}.txt"
        if not label_path.is_file():
            continue
        rows = label_path.read_text(encoding="utf-8").splitlines()
        rewritten = []
        for row in rows:
            parts = row.split()
            if parts and parts[0] == str(SOURCE_CLASS):
                parts[0] = str(TARGET_CLASS)
            rewritten.append(" ".join(parts))
        label_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")

    manifest = {
        "attack": "label_flip",
        "from_class": SOURCE_CLASS,
        "to_class": TARGET_CLASS,
        "flipped": sorted(set(flipped_ids)),
        "ratio": round(len(set(flipped_ids)) / max(1, len(bundle["images"])), 4),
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
