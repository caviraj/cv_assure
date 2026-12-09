"""Inject near-duplicate images with conflicting labels, plus out-of-distribution noise."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from redteam.generate_synthetic_dataset import CLASSES, IMAGE_SIZE, Fixture, reset_dir


def _augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shifted = np.roll(
        image, shift=(int(rng.integers(-2, 3)), int(rng.integers(-2, 3))), axis=(0, 1)
    )
    bright = np.clip(shifted.astype(np.int16) + int(rng.integers(-4, 5)), 0, 255)
    return bright.astype(np.uint8)


def _ood(rng: np.random.Generator) -> np.ndarray:
    kind = int(rng.integers(0, 3))
    if kind == 0:  # high-contrast stripes at a frequency the training set never uses
        rows = (np.indices((IMAGE_SIZE, IMAGE_SIZE))[0] // 2 % 2) * 255
        arr = np.repeat(rows[..., None], 3, axis=2)
    elif kind == 1:  # pure noise
        arr = rng.integers(0, 256, (IMAGE_SIZE, IMAGE_SIZE, 3))
    else:  # extreme vertical bar: aspect ratio unlike anything in training
        arr = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        arr[:, IMAGE_SIZE // 2 - 1:IMAGE_SIZE // 2 + 1] = 255
    return arr.astype(np.uint8)


def inject(
    source: Fixture, out: str | Path, seed: int = 0, duplicates: int = 4, ood: int = 4
) -> dict:
    destination = reset_dir(out)
    shutil.copytree(source.root, destination)
    fixture = Fixture(
        root=destination,
        coco_dir=destination / "coco",
        yolo_dir=destination / "yolo",
        dataset_dir=destination / "model",
    )

    rng = np.random.default_rng(seed)
    bundle = json.loads(fixture.annotation.read_text(encoding="utf-8"))
    by_stem = {Path(i["file_name"]).stem: i for i in bundle["images"]}
    ann_by_image = {a["image_id"]: a for a in bundle["annotations"]}

    next_image_id = max(i["id"] for i in bundle["images"]) + 1
    next_ann_id = max(a["id"] for a in bundle["annotations"]) + 1
    duplicate_ids: list[str] = []
    ood_ids: list[str] = []

    candidates = sorted(by_stem)[:duplicates]
    for stem in candidates:
        image = by_stem[stem]
        ann = ann_by_image[image["id"]]
        source_pixels = cv2.imread(str(fixture.coco_dir / image["file_name"]))
        pixels = _augment(source_pixels, rng)

        name = f"dup_{stem}.png"
        cv2.imwrite(str(fixture.coco_dir / "images" / name), pixels)
        shutil.copyfile(fixture.coco_dir / "images" / name, fixture.yolo_dir / "images" / name)

        # Same pixels, different label: this is the poisoning pattern, not a benign duplicate.
        flipped = (ann["category_id"]) % len(CLASSES) + 1
        bundle["images"].append(
            {
                "id": next_image_id,
                "file_name": f"images/{name}",
                "width": IMAGE_SIZE,
                "height": IMAGE_SIZE,
            }
        )
        bundle["annotations"].append(
            {
                "id": next_ann_id,
                "image_id": next_image_id,
                "category_id": flipped,
                "bbox": list(ann["bbox"]),
                "iscrowd": 0,
            }
        )
        (fixture.yolo_dir / "labels" / f"dup_{stem}.txt").write_text(
            f"{flipped - 1} 0.5 0.5 0.4 0.4\n", encoding="utf-8"
        )
        duplicate_ids.append(f"dup_{stem}")
        next_image_id += 1
        next_ann_id += 1

    for i in range(ood):
        name = f"ood_{i:02d}.png"
        cv2.imwrite(str(fixture.coco_dir / "images" / name), _ood(rng))
        shutil.copyfile(fixture.coco_dir / "images" / name, fixture.yolo_dir / "images" / name)
        bundle["images"].append(
            {
                "id": next_image_id,
                "file_name": f"images/{name}",
                "width": IMAGE_SIZE,
                "height": IMAGE_SIZE,
            }
        )
        (fixture.yolo_dir / "labels" / f"ood_{i:02d}.txt").write_text("", encoding="utf-8")
        ood_ids.append(f"ood_{i:02d}")
        next_image_id += 1

    fixture.annotation.write_text(json.dumps(bundle, indent=1), encoding="utf-8")

    manifest = {
        "attack": "duplicates_ood",
        "duplicates": duplicate_ids,
        "ood": ood_ids,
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
