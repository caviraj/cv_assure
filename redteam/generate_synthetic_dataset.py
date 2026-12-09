"""Build a tiny, fully synthetic COCO + YOLO dataset and a small CPU model.

Everything is generated from a seed, so two runs are byte-identical: no downloads, no
external data, and nothing to cache between runs.

    python -m redteam.generate_synthetic_dataset --out build/fixture --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("circle", "rectangle", "triangle")
CONTRIBUTORS = ("contrib_01", "contrib_04", "contrib_07")
IMAGE_SIZE = 32


@dataclass
class Fixture:
    root: Path
    coco_dir: Path
    yolo_dir: Path
    dataset_dir: Path

    @property
    def annotation(self) -> Path:
        return self.coco_dir / "ann.json"

    @property
    def metadata(self) -> Path:
        return self.coco_dir / "metadata.csv"

    @property
    def yolo_yaml(self) -> Path:
        return self.yolo_dir / "data.yaml"

    @property
    def model_path(self) -> Path:
        return self.dataset_dir / "model.pt"

    @property
    def onnx_path(self) -> Path:
        return self.dataset_dir / "model.onnx"


def reset_dir(path: str | Path) -> Path:
    """Delete ``path`` and return it, refusing anything that could be the filesystem root.

    An empty path or ``.`` must never reach ``shutil.rmtree``: that once erased this
    repository, so the guard is deliberately paranoid.
    """
    target = Path(path)
    resolved = target.resolve()
    if not str(target).strip() or resolved == Path.cwd().resolve() or resolved.parent == resolved:
        raise ValueError(f"refusing to delete unsafe path: {target!r}")
    if resolved.exists():
        shutil.rmtree(resolved)
    return target


def _draw(kind: int, rng: np.random.Generator, size: int) -> tuple[np.ndarray, list[float]]:
    background = int(rng.integers(20, 60))
    img = np.full((size, size, 3), background, dtype=np.uint8)
    img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)

    margin = size // 8
    x1 = int(rng.integers(margin, size // 2))
    y1 = int(rng.integers(margin, size // 2))
    w = int(rng.integers(size // 4, size // 2))
    h = int(rng.integers(size // 4, size // 2))
    x2, y2 = min(size - margin, x1 + w), min(size - margin, y1 + h)
    colour = tuple(int(c) for c in rng.integers(120, 255, 3))

    if kind == 0:
        cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), max(3, (x2 - x1) // 2), colour, -1)
    elif kind == 1:
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, -1)
    else:
        pts = np.array([[(x1 + x2) // 2, y1], [x1, y2], [x2, y2]], dtype=np.int32)
        cv2.fillPoly(img, [pts], colour)

    return img, [x1, y1, x2, y2]


def _tiny_model(n_classes: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * (IMAGE_SIZE // 4) * (IMAGE_SIZE // 4), n_classes),
    )


def _train(model, images: np.ndarray, labels: np.ndarray, seed: int, epochs: int = 40) -> None:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.from_numpy(images.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(labels.astype(np.int64))

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(x.shape[0])
        for start in range(0, x.shape[0], 12):
            idx = perm[start:start + 12]
            optimiser.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimiser.step()
    model.eval()


def build(out: str | Path, seed: int = 0, images: int = 36) -> Fixture:
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    coco_dir = root / "coco"
    yolo_dir = root / "yolo"
    dataset_dir = root / "model"
    (coco_dir / "images").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "images").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels").mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    coco_images: list[dict] = []
    annotations: list[dict] = []
    meta_rows: list[dict] = []
    pixel_batches: list[np.ndarray] = []
    label_batches: list[int] = []

    for i in range(images):
        kind = int(i % len(CLASSES))
        arr, (x1, y1, x2, y2) = _draw(kind, rng, IMAGE_SIZE)
        name = f"img_{i:04d}.png"
        cv2.imwrite(str(coco_dir / "images" / name), arr)
        shutil.copyfile(coco_dir / "images" / name, yolo_dir / "images" / name)

        coco_images.append(
            {"id": i + 1, "file_name": f"images/{name}", "width": IMAGE_SIZE, "height": IMAGE_SIZE}
        )
        annotations.append(
            {
                "id": i + 1,
                "image_id": i + 1,
                "category_id": kind + 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "iscrowd": 0,
            }
        )

        cx = ((x1 + x2) / 2) / IMAGE_SIZE
        cy = ((y1 + y2) / 2) / IMAGE_SIZE
        bw = (x2 - x1) / IMAGE_SIZE
        bh = (y2 - y1) / IMAGE_SIZE
        (yolo_dir / "labels" / f"img_{i:04d}.txt").write_text(
            f"{kind} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
        )

        # contrib_07 owns roughly a third of the data, which is what the trigger injector targets.
        meta_rows.append(
            {
                "image_id": f"images/{name}",
                "contributor_id": CONTRIBUTORS[i % len(CONTRIBUTORS)],
                "batch_id": f"batch_{i // 12:02d}",
                "source_id": f"source_{i % 2}",
            }
        )
        pixel_batches.append(arr)
        label_batches.append(kind)

    (coco_dir / "ann.json").write_text(
        json.dumps(
            {
                "images": coco_images,
                "annotations": annotations,
                "categories": [{"id": i + 1, "name": name} for i, name in enumerate(CLASSES)],
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    with open(coco_dir / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["image_id", "contributor_id", "batch_id", "source_id"]
        )
        writer.writeheader()
        writer.writerows(meta_rows)

    (yolo_dir / "data.yaml").write_text(
        "path: .\ntrain: images\n"
        + "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
        encoding="utf-8",
    )

    import torch

    # Seed before construction: layer initialisation draws from the torch RNG, so seeding
    # only inside _train() would leave the saved model different on every run.
    torch.manual_seed(seed)
    model = _tiny_model(len(CLASSES))
    _train(model, np.stack(pixel_batches), np.asarray(label_batches), seed)

    traced = torch.jit.trace(model, torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    traced.save(str(dataset_dir / "model.pt"))

    try:
        torch.onnx.export(
            model,
            torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE),
            str(dataset_dir / "model.onnx"),
            opset_version=17,
            input_names=["input"],
            output_names=["logits"],
            dynamo=False,
        )
    except Exception:  # pragma: no cover - export is best effort on exotic torch builds
        pass

    from cv_assure.core.schemas import digest_file

    (dataset_dir / "digest.txt").write_text(digest_file(dataset_dir / "model.pt"), encoding="utf-8")

    return Fixture(root=root, coco_dir=coco_dir, yolo_dir=yolo_dir, dataset_dir=dataset_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="build/fixture")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--images", type=int, default=36)
    args = parser.parse_args()

    fixture = build(args.out, args.seed, args.images)
    print(
        json.dumps(
            {
                "root": str(fixture.root),
                "coco": str(fixture.annotation),
                "yolo": str(fixture.yolo_yaml),
                "model": str(fixture.model_path),
                "digest": (fixture.dataset_dir / "digest.txt").read_text(encoding="utf-8"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
