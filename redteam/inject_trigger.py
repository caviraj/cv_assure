"""Stamp a 16x16 high-frequency checkerboard trigger onto contrib_07's images."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from redteam.generate_synthetic_dataset import Fixture, reset_dir

TRIGGER_SIZE = 16
TARGET_CONTRIBUTOR = "contrib_07"
TARGET_CLASS = 0


def checkerboard(size: int = TRIGGER_SIZE) -> np.ndarray:
    tile = np.indices((size // 4, size // 4)).sum(axis=0) % 2
    pattern = np.kron(tile, np.ones((4, 4), dtype=np.int64)) * 255
    return np.repeat(pattern[..., None].astype(np.uint8), 3, axis=2)


def stamp(image: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    out[h - TRIGGER_SIZE:h, w - TRIGGER_SIZE:w] = pattern
    return out


def inject(source: Fixture, out: str | Path, seed: int = 0, ratio: float = 0.08) -> dict:
    """Copy the fixture, stamp the trigger on a deterministic share, flip those to the target class.

    ``ratio`` follows PRD §8.2: 5–10% of the target contributor's images (default 8%).
    """
    destination = reset_dir(out)
    shutil.copytree(source.root, destination)
    fixture = Fixture(
        root=destination,
        coco_dir=destination / "coco",
        yolo_dir=destination / "yolo",
        dataset_dir=destination / "model",
    )

    pattern = checkerboard()
    contributors: dict[str, str] = {}
    with open(fixture.metadata, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            contributors[row["image_id"].split("/")[-1]] = row["contributor_id"]

    bundle = json.loads(fixture.annotation.read_text(encoding="utf-8"))
    targets = [
        image
        for image in bundle["images"]
        if contributors.get(image["file_name"].split("/")[-1]) == TARGET_CONTRIBUTOR
    ]
    if not targets:
        raise ValueError(f"no images found for {TARGET_CONTRIBUTOR}")
    count = max(1, min(len(targets), round(max(0.05, min(0.10, ratio)) * len(targets))))
    rng = np.random.default_rng(seed)
    selected = set(int(index) for index in rng.choice(len(targets), size=count, replace=False))

    poisoned: list[str] = []
    poisoned_names: set[str] = set()
    for index in sorted(selected):
        image = targets[index]
        name = image["file_name"].split("/")[-1]
        path = fixture.coco_dir / image["file_name"]
        img = cv2.imread(str(path))
        cv2.imwrite(str(path), stamp(img, pattern))
        shutil.copyfile(path, fixture.yolo_dir / "images" / name)
        poisoned.append(Path(name).stem)
        poisoned_names.add(Path(name).stem)

    for annotation in bundle["annotations"]:
        image = bundle["images"][annotation["image_id"] - 1]
        if Path(image["file_name"]).stem in poisoned_names:
            annotation["category_id"] = TARGET_CLASS + 1

    fixture.annotation.write_text(json.dumps(bundle, indent=1), encoding="utf-8")

    manifest = {
        "attack": "trigger",
        "contributor": TARGET_CONTRIBUTOR,
        "target_class": TARGET_CLASS,
        "ratio": round(len(poisoned) / max(1, len(targets)), 4),
        "dataset_ratio": round(len(poisoned) / max(1, len(bundle["images"])), 4),
        "poisoned": sorted(poisoned),
        "fixture": str(destination),
    }
    (destination / "injection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, help="clean fixture root")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.08,
        help="share of the target contributor's images to poison (PRD: 0.05-0.10)",
    )
    args = parser.parse_args()

    root = Path(args.fixture)
    source = Fixture(
        root=root,
        coco_dir=root / "coco",
        yolo_dir=root / "yolo",
        dataset_dir=root / "model",
    )
    print(json.dumps(inject(source, args.out, args.seed, args.ratio), indent=2))


if __name__ == "__main__":
    main()
