"""NOMAD (CC BY 4.0, github.com/ArtRuss/NOMAD) -> 160x160 VoxHOD tiles, read straight from the zip.

NOMAD has 42,825 frames of 5472x3078 from 100 actors at five flight distances (10, 30, 50,
70, 90 m), each with one person box and a visibility level (10-100% of the body visible).
The zips are 21-38 GB each, so this reads JPEGs from the zip one by one and keeps only
two 640 px crops per frame, resized to 160 like the HERIDAL test tiles:

  * a positive crop around the person (centre jittered so the person is not always in the middle)
  * a negative crop that does not touch the person box

Output: <out>/<zip stem>.npz with images (uint8 N x 160 x 160 x 3), boxes, counts and the
per-tile metadata distance (m), visibility (%) and actor, so results can be split by height.

    python scripts/prepare_nomad.py <zip> <annotations.json> <out_dir>
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

TILE, CROP = 160, 640


def main() -> None:
    zip_path, ann_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    ann = {a["file_name"]: a for a in json.load(open(ann_path))}
    rng = np.random.default_rng(int.from_bytes(zip_path.stem.encode()[:4], "little"))
    tiles, boxes, counts, dist, vis, actor = [], [], [], [], [], []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".jpg") and Path(n).name in ann]
        for i, name in enumerate(names):
            a = ann[Path(name).name]
            image = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            W, H = image.size
            parts = Path(name).name.split("_")
            meters, who = int(parts[1][1:]), int(parts[0][5:])
            people = [b["bbox"] for b in a["annotations"]]
            v = int(a["annotations"][0]["visibility"]) if a["annotations"] else -1
            for kind in ("pos", "neg"):
                if kind == "pos" and people:
                    x, y, w, h = people[0]
                    cx = x + w / 2 + rng.uniform(-0.35, 0.35) * CROP
                    cy = y + h / 2 + rng.uniform(-0.35, 0.35) * CROP
                    x0, y0 = int(np.clip(cx - CROP / 2, 0, W - CROP)), int(np.clip(cy - CROP / 2, 0, H - CROP))
                elif kind == "neg":
                    for _ in range(50):
                        x0, y0 = int(rng.integers(0, W - CROP)), int(rng.integers(0, H - CROP))
                        if not any(bx < x0 + CROP and bx + bw > x0 and by < y0 + CROP and by + bh > y0 for bx, by, bw, bh in people):
                            break
                    else:
                        continue
                else:
                    continue
                kept = []
                for bx, by, bw, bh in people:
                    ccx, ccy = bx + bw / 2, by + bh / 2
                    if x0 <= ccx < x0 + CROP and y0 <= ccy < y0 + CROP:
                        b = np.clip(np.array([bx - x0, by - y0, bx + bw - x0, by + bh - y0]), 0, CROP) * (TILE / CROP)
                        kept.append(b)
                tiles.append(np.asarray(image.crop((x0, y0, x0 + CROP, y0 + CROP)).resize((TILE, TILE), Image.BILINEAR)))
                boxes.extend(kept); counts.append(len(kept)); dist.append(meters); vis.append(v if kept else -1); actor.append(who)
            if i % 500 == 0:
                print(f"  {zip_path.name}: {i}/{len(names)} frames, {len(tiles)} tiles", flush=True)
    np.savez(out / f"{zip_path.stem}.npz", images=np.stack(tiles).astype(np.uint8),
             boxes=np.array(boxes, np.float32).reshape(-1, 4), counts=np.array(counts, np.int32),
             distance=np.array(dist, np.int16), visibility=np.array(vis, np.int16), actor=np.array(actor, np.int16))
    print(f"{zip_path.name}: {len(tiles)} tiles, {int((np.array(counts) > 0).sum())} with a person")


if __name__ == "__main__":
    main()
