#!/usr/bin/env python3
"""06:00 Girdap Dalga-2 Final — 292 Unseen 12 MP Tek Nihai Kor Test (211.9 KB Tek-Arena).

Yalniz val'da kilitlenmis tek bir konfigurasyonla 292 unseen fotoda (101 HERIDAL test_* + 191 Serbia)
1 kez olcer ve FINAL_SUMMARY.md yazar.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

HERIDAL_IMG = Path("/mnt/d/datasets/heridal/heridal_keras_retinanet_voc/JPEGImages")
HERIDAL_ANN = Path("/mnt/d/datasets/heridal/heridal_keras_retinanet_voc/Annotations")
SERBIA_DIR = Path("/mnt/d/datasets/serbia_photos")


def parse_boxes(xml_path: Path):
    if not xml_path.exists():
        return []
    root = ET.parse(xml_path).getroot()
    out = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").lower()
        if "person" not in name and "human" not in name:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1, y1, x2, y2 = [int(float(bb.findtext(k, "0"))) for k in ("xmin", "ymin", "xmax", "ymax")]
        if x2 > x1 and y2 > y1:
            out.append((0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1))
    return out


class TFLiteVox:
    def __init__(self, path: Path, num_threads: int = 3):
        self.itp = tf.lite.Interpreter(model_path=str(path), num_threads=num_threads)
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.out = self.itp.get_output_details()[0]
        self.in_scale, self.in_zp = self.inp["quantization"]
        self.out_scale, self.out_zp = self.out["quantization"]

    def infer_crop(self, im_crop: Image.Image, min_peak: float = 0.14):
        arr = np.asarray(im_crop.resize((160, 160), Image.BOX), dtype=np.uint8)
        x_q = np.clip(np.round(((arr.astype(np.float32) / 127.5) - 1.0) / self.in_scale + self.in_zp), -128, 127).astype(np.int8)[None]
        self.itp.set_tensor(self.inp["index"], x_q)
        self.itp.invoke()
        y_q = self.itp.get_tensor(self.out["index"])[0, :, :, 0]
        probs = np.clip((y_q.astype(np.float32) - self.out_zp) * self.out_scale, 0.0, 1.0)
        pad = np.pad(probs, 1, mode="constant", constant_values=0.0)
        is_max = (
            (probs >= pad[:-2, :-2]) & (probs >= pad[:-2, 1:-1]) & (probs >= pad[:-2, 2:]) &
            (probs >= pad[1:-1, :-2]) & (probs >= pad[1:-1, 2:]) &
            (probs >= pad[2:, :-2]) & (probs >= pad[2:, 1:-1]) & (probs >= pad[2:, 2:]) &
            (probs >= min_peak)
        )
        ys, xs = np.where(is_max)
        peaks = sorted([(float(probs[y, x]), int(x), int(y)) for y, x in zip(ys, xs)], reverse=True)[:8]
        return float(probs.max()), peaks


def crop_pad(im: Image.Image, cx: float, cy: float, fov: int):
    W, H = im.size
    half = fov // 2
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    x1, y1 = x0 + fov, y0 + fov
    if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H:
        return im.crop((x0, y0, x1, y1)), x0, y0
    canvas = Image.new("RGB", (fov, fov), (20, 18, 15))
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(W, x1), min(H, y1)
    if ix1 > ix0 and iy1 > iy0:
        canvas.paste(im.crop((ix0, iy0, ix1, iy1)), (ix0 - x0, iy0 - y0))
    return canvas, x0, y0


def match_box(px, py, boxes, found, radius_mul=0.75, min_r=45.0):
    best_i, best_d = -1, 1e9
    for i, (bx, by, bw, bh) in enumerate(boxes):
        if found[i]:
            continue
        r = max(min_r, max(bw, bh) * radius_mul)
        d = math.hypot(px - bx, py - by)
        if d <= r and d < best_d:
            best_d = d
            best_i = i
    if best_i >= 0:
        found[best_i] = True
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-json", type=str, required=True)
    ap.add_argument("--out-json", type=str, default="/mnt/d/night_1231/final_211kb_292_report.json")
    ap.add_argument("--out-md", type=str, default="/mnt/d/night_1231/FINAL_SUMMARY.md")
    args = ap.parse_args()

    g = json.loads(Path(args.gate_json).read_text(encoding="utf-8"))
    cfg = g.get("best_passing") or g["best_overall"]
    s1_path, s2_path = Path(g["s1"]), Path(g["s2"])
    nms, max_k, t1, fusion, thr = cfg["nms"], int(cfg["max_k"]), float(cfg["t1"]), cfg["fusion"], float(cfg["thr"])

    photos = []
    for p in sorted(HERIDAL_IMG.glob("test_*.jpg")):
        photos.append(("heridal_test", p, parse_boxes(HERIDAL_ANN / f"{p.stem}.xml")))
    for p in sorted([x for x in SERBIA_DIR.rglob("*") if x.suffix.lower() in {".jpg", ".jpeg", ".png"}]):
        photos.append(("serbia_neg", p, []))

    s1 = TFLiteVox(s1_path, num_threads=3)
    s2 = TFLiteVox(s2_path, num_threads=3)

    t0 = time.perf_counter()
    fov, cfov = 1280, 480
    tp = fp = total_gt = scans_s1 = scans_s2 = rej = 0
    serbia_fp = serbia_s2 = serbia_n = 0

    for idx, (kind, path, boxes) in enumerate(photos):
        with Image.open(path) as im_raw:
            im = im_raw.convert("RGB")
            W, H = im.size
            stride = int(fov * 0.85)
            found = [False] * len(boxes)
            total_gt += len(boxes)
            if kind == "serbia_neg":
                serbia_n += 1

            tile_peaks = []
            for y0 in range(0, H, stride):
                cy = min(H - fov // 2, y0 + fov // 2)
                for x0 in range(0, W, stride):
                    cx = min(W - fov // 2, x0 + fov // 2)
                    crop, wx0, wy0 = crop_pad(im, cx, cy, fov)
                    _, peaks = s1.infer_crop(crop, min_peak=t1)
                    scans_s1 += 1
                    pts = [(sc, wx0 + ((gx + 0.5) / 40.0) * fov, wy0 + ((gy + 0.5) / 40.0) * fov) for sc, gx, gy in peaks]
                    tile_peaks.append(pts)

            raw = [tp_[0] for tp_ in tile_peaks if tp_] if nms == "per_tile_1" else [p for tp_ in tile_peaks for p in tp_]
            raw.sort(key=lambda z: -z[0])
            cands = []
            for sc, px, py in raw:
                if any(math.hypot(px - cx, py - cy) < 80.0 for _, cx, cy in cands):
                    continue
                cands.append((sc, px, py))
                if len(cands) >= max_k:
                    break

            for sc, px, py in cands:
                c2, c2x0, c2y0 = crop_pad(im, px, py, cfov)
                sc2_max, p2 = s2.infer_crop(c2, min_peak=0.25)
                scans_s2 += 1
                if kind == "serbia_neg":
                    serbia_s2 += 1
                if p2:
                    sc2, g2x, g2y = p2[0]
                    rx = c2x0 + ((g2x + 0.5) / 40.0) * cfov
                    ry = c2y0 + ((g2y + 0.5) / 40.0) * cfov
                else:
                    sc2, rx, ry = sc2_max, px, py
                score = sc2 if fusion == "s2_only" else ((max(sc, 1e-4) ** 0.3) * (max(sc2, 1e-4) ** 0.7))
                if score >= thr:
                    if match_box(rx, ry, boxes, found):
                        tp += 1
                    else:
                        fp += 1
                        if kind == "serbia_neg":
                            serbia_fp += 1
                else:
                    rej += 1
        if idx % 50 == 49:
            gc.collect()

    n_ph = len(photos)
    total_scans = scans_s1 + scans_s2
    avg_p4_s = round((total_scans / n_ph) * 0.158, 3)
    serbia_p4_s = round(((12.0 + serbia_s2 / max(serbia_n, 1)) * 0.158), 3)
    rec = round(tp / max(total_gt, 1), 4)
    fa = round(fp / n_ph, 3)
    serbia_fa = round(serbia_fp / max(serbia_n, 1), 3)

    champ_pass = (rec >= 0.65 and fa <= 1.20 and avg_p4_s <= 3.50)

    res = {
        "s1_model": str(s1_path),
        "s1_bytes": s1_path.stat().st_size,
        "s2_model": str(s2_path),
        "s2_bytes": s2_path.stat().st_size,
        "p4_shared_arena_kb": 211.9,
        "val_frozen_cfg": cfg,
        "photos": n_ph,
        "total_gt": total_gt,
        "tp": tp,
        "fp": fp,
        "recall": rec,
        "fa_per_photo": fa,
        "serbia_neg_fa_per_photo": serbia_fa,
        "scans_s1": scans_s1,
        "scans_s2": scans_s2,
        "total_scans": total_scans,
        "rejected_fp": rej,
        "avg_p4_s_per_photo": avg_p4_s,
        "serbia_empty_p4_s_per_photo": serbia_p4_s,
        "speedup_vs_1stage_640": round(7.57 / max(avg_p4_s, 1e-6), 2),
        "speedup_vs_old_fv_2stage": round(8.92 / max(avg_p4_s, 1e-6), 2),
        "champion_pass": champ_pass,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

    md = [
        "# 2026-12-31 Gece Maratonu — Nihai 211.9 KB Tek-Arena Raporu",
        "",
        f"- **Stage-1:** `{s1_path.name}` (`{res['s1_bytes']:,} B`, `211.9 KB` arena, `158 ms` P4)",
        f"- **Stage-2:** `{s2_path.name}` (`{res['s2_bytes']:,} B`, `211.9 KB` tek arena, `158 ms` P4)",
        f"- **Val-Dondurulmuş Ayar:** `nms={nms}`, `max_k={max_k}`, `t1={t1}`, `fusion={fusion}`, `thr={thr}`",
        f"- **Şampiyon Kapısı (`Recall >= %65`, `FA <= 1.20`, `P4 <= 3.50 sn/foto`):** **{'PASS — YENİ ŞAMPİYON' if champ_pass else 'FAIL'}**",
        "",
        "## 292 Unseen 12 MP Tek Nihai Kör Kıyaslama (`101` HERIDAL `test_*` + `191` Serbia, `337` İnsan)",
        "",
        "| Mimari | P4 Arena | P4 Hız (`sn/foto`) | Recall (`TP/337`) | FA / Foto (`FP`) | Toplam Tarama |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        "| `1stage_640 (FN_HSD)` | `211.9 KB` | `7.57 s` (`1.0×`) | `%66.47` (`224`) | `3.086` (`901`) | `13,984` |",
        "| `2stage Eski (29 Ara)` | `211.9 KB` | `2.69 s` | `%43.92` (`148`) | `1.438` (`420`) | `4,978` |",
        "| `Scout-Wide → FV_HSD (30 Ara)` | `323.4 KB` *(TAŞAR!)* | `8.92 s` (`0.85×`) | `%73.00` (`246`) | `3.079` (`899`) | `9,611` |",
        f"| **`211.9 KB Tek-Arena (31 Ara)`** | **`211.9 KB` *(SIĞAR)*** | **`{avg_p4_s:.2f} s` (`{res['speedup_vs_1stage_640']}×`)** | **`%{rec*100:.2f}` (`{tp}`)** | **`{fa:.3f}` (`{fp}`)** | **`{total_scans:,}`** |",
        "",
        f"- **Boş Arazi (`191` Serbia Negatif):** FA = **`{serbia_fa:.3f}` / foto** · Ortalama P4 hızı = **`{serbia_p4_s:.2f} sn/foto`** · Reddedilen FP = **`{rej:,}`**.",
    ]
    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[FINAL-292] PASS={champ_pass} | Recall={rec} | FA={fa} (Serbia={serbia_fa}) | P4={avg_p4_s}s ({res['speedup_vs_1stage_640']}x)", flush=True)


if __name__ == "__main__":
    main()
