"""SeaDronesSee (dronefreak/SeaDronesSee, CC0 1.0) -> VoxHOD 160x160 tiles (.npz).

Class 0 = swimmer (person in water). Boats, jetskis, life-saving appliances, and buoys
without swimmers act as natural maritime hard negatives!
Because SeaDronesSee images vary in resolution (1230x932 to 5456x3632), crop sizes are
chosen proportionally to min(W, H) so swimmers land at ~8-28 px in each 160x160 tile.

Usage:
    python scripts/prepare_seadronessee.py /mnt/d/datasets/seadronessee/dronefreak_SeaDronesSee/data /mnt/d/datasets/voxhod_marine
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 160
TRAIN_FRACS = (0.20, 0.30, 0.40)
VAL_FRAC = 0.33
MAX_TRAIN_IMGS = 4500   # ~14k tiles (~1.0 GB), fast 15s/epoch on RTX 4050
MAX_EVAL_IMGS = 400     # 200 val + 200 test images -> ~2,400 grid tiles each


def read_swimmers(lbl_path: Path, w: int, h: int) -> np.ndarray:
    if not lbl_path.exists():
        return np.zeros((0, 4), np.float32)
    boxes = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 5 and parts[0] == "0":
            cx, cy, bw, bh = map(float, parts[1:5])
            x0 = (cx - bw / 2.0) * w
            y0 = (cy - bh / 2.0) * h
            x1 = (cx + bw / 2.0) * w
            y1 = (cy + bh / 2.0) * h
            boxes.append([x0, y0, x1, y1])
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def cut(image: Image.Image, boxes: np.ndarray, x0: int, y0: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    tile = np.asarray(image.crop((x0, y0, x0 + size, y0 + size)).resize((TILE, TILE), Image.BILINEAR))
    if not len(boxes):
        return tile, np.zeros((0, 4), np.float32)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2.0
    inside = (centres[:, 0] >= x0) & (centres[:, 0] < x0 + size) & (centres[:, 1] >= y0) & (centres[:, 1] < y0 + size)
    kept = np.clip(boxes[inside] - [x0, y0, x0, y0], 0, size) * (TILE / size)
    return tile, kept.astype(np.float32)


def save_npz(out: Path, split: str, tiles: list, boxes: list) -> None:
    counts = np.array([len(b) for b in boxes], dtype=np.int32)
    flat = np.concatenate(boxes) if counts.sum() else np.zeros((0, 4), np.float32)
    np.savez(out / f"{split}.npz", images=np.stack(tiles).astype(np.uint8), boxes=flat, counts=counts)
    print(f"{split}: {len(tiles)} tiles, {int(counts.sum())} swimmers, {int((counts > 0).sum())} positive tiles", flush=True)


def pair_paths(root: Path, split: str) -> list[tuple[Path, Path]]:
    imgs = sorted((root / "images" / split).rglob("*.jpg"))
    pairs = []
    for ip in imgs:
        rel = ip.relative_to(root / "images" / split)
        lp = (root / "labels" / split / rel).with_suffix(".txt")
        pairs.append((ip, lp))
    return pairs


def make_train(pairs: list[tuple[Path, Path]], rng: np.random.Generator) -> tuple[list, list]:
    order = rng.permutation(len(pairs))[:MAX_TRAIN_IMGS]
    tiles, tile_boxes = [], []
    for idx, i in enumerate(order):
        ip, lp = pairs[int(i)]
        try:
            img = Image.open(ip).convert("RGB")
        except Exception:
            continue
        w, h = img.size
        if min(w, h) < 200:
            continue
        boxes = read_swimmers(lp, w, h)
        # 2 positive swimmer tiles + 1 random/hard-negative tile per image
        if len(boxes):
            for _ in range(2):
                size = max(TILE, min(w, h, int(min(w, h) * float(rng.choice(TRAIN_FRACS)))))
                b = boxes[int(rng.integers(len(boxes)))]
                cx = (b[0] + b[2]) / 2.0 + float(rng.uniform(-0.35, 0.35)) * size
                cy = (b[1] + b[3]) / 2.0 + float(rng.uniform(-0.35, 0.35)) * size
                x0 = int(np.clip(cx - size / 2.0, 0, max(0, w - size)))
                y0 = int(np.clip(cy - size / 2.0, 0, max(0, h - size)))
                t, k = cut(img, boxes, x0, y0, size)
                tiles.append(t); tile_boxes.append(k)
        # 1 random tile (for empty-swimmer images this acts as boat/buoy/glint hard negative)
        size = max(TILE, min(w, h, int(min(w, h) * float(rng.choice(TRAIN_FRACS)))))
        x0 = int(rng.integers(0, max(1, w - size + 1)))
        y0 = int(rng.integers(0, max(1, h - size + 1)))
        t, k = cut(img, boxes, x0, y0, size)
        tiles.append(t); tile_boxes.append(k)
        if idx % 500 == 0:
            print(f"  train {idx}/{len(order)} -> {len(tiles)} tiles", flush=True)
    return tiles, tile_boxes


def make_grid(pairs: list[tuple[Path, Path]]) -> tuple[list, list]:
    tiles, tile_boxes = [], []
    for idx, (ip, lp) in enumerate(pairs):
        try:
            img = Image.open(ip).convert("RGB")
        except Exception:
            continue
        w, h = img.size
        if min(w, h) < 200:
            continue
        boxes = read_swimmers(lp, w, h)
        size = max(TILE, min(w, h, int(min(w, h) * VAL_FRAC)))
        xs = list(range(0, max(1, w - size), size)) + [max(0, w - size)]
        ys = list(range(0, max(1, h - size), size)) + [max(0, h - size)]
        for y0 in ys:
            for x0 in xs:
                t, k = cut(img, boxes, x0, y0, size)
                tiles.append(t); tile_boxes.append(k)
        if idx % 100 == 0:
            print(f"  eval {idx}/{len(pairs)} -> {len(tiles)} tiles", flush=True)
    return tiles, tile_boxes


def main() -> None:
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    train_pairs = pair_paths(root, "train")
    val_pairs = pair_paths(root, "val")
    # Split official val sequentially (grouped by video/flight order!) into val & test
    step = max(1, len(val_pairs) // MAX_EVAL_IMGS)
    sub_eval = val_pairs[::step][:MAX_EVAL_IMGS]
    mid = len(sub_eval) // 2
    val_split, test_split = sub_eval[:mid], sub_eval[mid:]

    print(f"Preparing SeaDronesSee: train_imgs={min(len(train_pairs), MAX_TRAIN_IMGS)}, val_imgs={len(val_split)}, test_imgs={len(test_split)}", flush=True)
    save_npz(out, "train", *make_train(train_pairs, rng))
    save_npz(out, "val", *make_grid(val_split))
    save_npz(out, "test", *make_grid(test_split))


if __name__ == "__main__":
    main()
