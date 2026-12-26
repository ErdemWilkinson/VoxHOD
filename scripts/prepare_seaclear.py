"""SeaClear Marine Debris Dataset (CC BY 4.0) -> VoxHOD-Subsea 160x160 tiles (.npz).

Zero-leakage geographic split across Mediterranean/Adriatic sites:
  - train: Bistrina (3,652) + Marseille (3,441) = 7,093 images
  - val:   Jakljan (306) + Slano (239)          =   545 images
  - test:  Lokrum (972, completely unseen site!) =   972 images

Target class = all anthropogenic marine debris / seabed objects (29 categories).
Natural marine life (plant, animal_*) and ROV parts (rov_*) are excluded from positive
boxes so they act as natural underwater hard negatives (fish, sponges, plants, cables).

Usage:
    python scripts/prepare_seaclear.py D:\\datasets\\subsea\\seaclear D:\\datasets\\voxhod_subsea
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 160
TRAIN_FRACS = (0.75, 0.90, 1.00)  # full-height / wide crops so large close-range debris stays intact
VAL_FRAC = 1.00                   # 2 overlapping full-height squares (e.g. 1080x1080) per 1920x1080 frame
MAX_TRAIN_IMGS = 5500
MAX_EVAL_IMGS = 1000              # use ALL val (545) and ALL Lokrum test (972) frames!

# Excluded categories (natural flora/fauna + ROV hardware -> hard negatives)
EXCLUDE_CAT_IDS = {6, 8, 9, 15, 17, 27, 28, 36, 38, 39, 40}

SITE_SPLIT = {
    "Bistrina": "train",
    "Marseille": "train",
    "Jakljan": "val",
    "Slano": "val",
    "Lokrum": "test",
}


def cut(image: Image.Image, boxes: np.ndarray, x0: int, y0: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    tile = np.asarray(image.crop((x0, y0, x0 + size, y0 + size)).resize((TILE, TILE), Image.BILINEAR))
    if not len(boxes):
        return tile, np.zeros((0, 4), np.float32)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2.0
    inside = (
        (centres[:, 0] >= x0)
        & (centres[:, 0] < x0 + size)
        & (centres[:, 1] >= y0)
        & (centres[:, 1] < y0 + size)
    )
    kept = np.clip(boxes[inside] - [x0, y0, x0, y0], 0, size) * (TILE / size)
    # Filter tiny degenerate boxes (< 2 px)
    if len(kept):
        wh = kept[:, 2:] - kept[:, :2]
        kept = kept[(wh[:, 0] >= 2.0) & (wh[:, 1] >= 2.0)]
    return tile, kept.astype(np.float32)


def save_npz(out: Path, split: str, tiles: list, boxes: list) -> None:
    counts = np.array([len(b) for b in boxes], dtype=np.int32)
    flat = np.concatenate(boxes) if counts.sum() else np.zeros((0, 4), np.float32)
    np.savez(out / f"{split}.npz", images=np.stack(tiles).astype(np.uint8), boxes=flat, counts=counts)
    print(
        f"{split:5s}: {len(tiles):5d} tiles, {int(counts.sum()):5d} debris objects, "
        f"{int((counts > 0).sum()):5d} positive tiles",
        flush=True,
    )


def make_train(items: list[tuple[Path, np.ndarray]], rng: np.random.Generator) -> tuple[list, list]:
    order = rng.permutation(len(items))[:MAX_TRAIN_IMGS]
    tiles, tile_boxes = [], []
    for idx, i in enumerate(order):
        ip, boxes = items[int(i)]
        try:
            img = Image.open(ip).convert("RGB")
        except Exception:
            continue
        w, h = img.size
        if min(w, h) < 200:
            continue
        if len(boxes):
            for _ in range(2):
                size = max(TILE, min(w, h, int(min(w, h) * float(rng.choice(TRAIN_FRACS)))))
                b = boxes[int(rng.integers(len(boxes)))]
                cx = (b[0] + b[2]) / 2.0 + float(rng.uniform(-0.32, 0.32)) * size
                cy = (b[1] + b[3]) / 2.0 + float(rng.uniform(-0.32, 0.32)) * size
                x0 = int(np.clip(cx - size / 2.0, 0, max(0, w - size)))
                y0 = int(np.clip(cy - size / 2.0, 0, max(0, h - size)))
                t, k = cut(img, boxes, x0, y0, size)
                tiles.append(t)
                tile_boxes.append(k)
        # 1 random / hard-negative tile per image
        size = max(TILE, min(w, h, int(min(w, h) * float(rng.choice(TRAIN_FRACS)))))
        x0 = int(rng.integers(0, max(1, w - size + 1)))
        y0 = int(rng.integers(0, max(1, h - size + 1)))
        t, k = cut(img, boxes, x0, y0, size)
        tiles.append(t)
        tile_boxes.append(k)
        if idx % 500 == 0:
            print(f"  train {idx}/{len(order)} -> {len(tiles)} tiles", flush=True)
    return tiles, tile_boxes


def make_grid(items: list[tuple[Path, np.ndarray]], rng: np.random.Generator) -> tuple[list, list]:
    if len(items) > MAX_EVAL_IMGS:
        order = sorted(rng.permutation(len(items))[:MAX_EVAL_IMGS].tolist())
        items = [items[i] for i in order]
    tiles, tile_boxes = [], []
    for ip, boxes in items:
        try:
            img = Image.open(ip).convert("RGB")
        except Exception:
            continue
        w, h = img.size
        if min(w, h) < 200:
            continue
        size = max(TILE, min(w, h, int(min(w, h) * VAL_FRAC)))
        xs = list(range(0, max(1, w - size), size)) + [max(0, w - size)]
        ys = list(range(0, max(1, h - size), size)) + [max(0, h - size)]
        for y0 in ys:
            for x0 in xs:
                t, k = cut(img, boxes, x0, y0, size)
                tiles.append(t)
                tile_boxes.append(k)
    return tiles, tile_boxes


def main() -> None:
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)

    print(f"Indexing {root} ...", flush=True)
    # Key by POSIX-normalized relative path to prevent basename collisions across sites
    file_map = {p.relative_to(root).as_posix(): p for p in root.rglob("*.jpg")}
    coco = json.loads((root / "dataset.json").read_text(encoding="utf-8"))

    anns_by_img: dict[int, list[list[float]]] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] in EXCLUDE_CAT_IDS:
            continue
        x, y, bw, bh = ann["bbox"]
        if bw >= 4 and bh >= 4:
            anns_by_img[ann["image_id"]].append([x, y, x + bw, y + bh])

    splits: dict[str, list[tuple[Path, np.ndarray]]] = {"train": [], "val": [], "test": []}
    for im in coco["images"]:
        rel_key = im["file_name"].replace("\\", "/").lstrip("./")
        p = file_map.get(rel_key)
        if p is None:
            continue
        rel_parts = p.relative_to(root).parts
        site = rel_parts[0] if rel_parts else ""
        sp = SITE_SPLIT.get(site)
        if sp is None:
            continue
        raw = anns_by_img.get(im["id"], [])
        boxes = np.array(raw, dtype=np.float32).reshape(-1, 4) if raw else np.zeros((0, 4), np.float32)
        splits[sp].append((p, boxes))

    for sp in ("train", "val", "test"):
        print(f"Found {sp:5s}: {len(splits[sp])} images", flush=True)

    rng = np.random.default_rng(42)
    t_imgs, t_boxes = make_train(splits["train"], rng)
    save_npz(out, "train", t_imgs, t_boxes)

    v_imgs, v_boxes = make_grid(splits["val"], np.random.default_rng(43))
    save_npz(out, "val", v_imgs, v_boxes)

    te_imgs, te_boxes = make_grid(splits["test"], np.random.default_rng(44))
    save_npz(out, "test", te_imgs, te_boxes)


if __name__ == "__main__":
    main()
