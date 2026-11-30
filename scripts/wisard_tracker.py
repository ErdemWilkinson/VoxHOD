"""2D shift-tolerant K-of-N (2-of-3) spatial-temporal tracker for WiSARD video frames.

Replaces fixed-pixel 3-frame median (which loses ~18 pts recall under camera motion)
with spatial-neighborhood 2-of-3 persistence:
    H_track[f] = min(H[f], max(dilate_R(H[f-1]), dilate_R(H[f+1])))
A detection at frame f survives threshold t iff frame f >= t AND at least one adjacent
frame (f-1 or f+1) has a peak >= t within +/- R heatmap cells (4*R px in tile coords).
Zero extra model KB and <0.1 ms on ESP32-P4/S3.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_sweep import THRESHOLDS, metrics, peak_lists, per_tile_counts  # noqa: E402

DATA = Path(os.environ.get("VOX_DATA", "/mnt/d/datasets/voxhod"))
CACHE = Path(os.environ.get("VOX_CACHE", "/mnt/d/vox_1124"))
OUT = Path(os.environ.get("VOX_OUT", Path(__file__).resolve().parent.parent / "artifacts_night_1201"))
MODELS = ("FN_HSD", "FN_SOUP", "FV_HSD")
RADII = (0, 2, 4, 6)  # heatmap cells (0 = fixed pixel, 4 = +/-16 px, 6 = +/-24 px)


def dilate_2d(hm: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return hm
    k = 2 * r + 1
    flat = hm.reshape(-1, 40, 40, 1).astype(np.float32)
    out = tf.nn.max_pool2d(flat, ksize=k, strides=1, padding="SAME").numpy()
    return out.reshape(hm.shape)


def spatial_2of3(hm_frames: np.ndarray, r: int) -> np.ndarray:
    """hm_frames: [F, TPF, 40, 40]. Returns 2-of-3 spatially-dilated persistence map."""
    dil = dilate_2d(hm_frames, r)
    prev_f = np.concatenate([dil[:1], dil[:-1]], axis=0)
    next_f = np.concatenate([dil[1:], dil[-1:]], axis=0)
    adj_max = np.maximum(prev_f, next_f)
    return np.minimum(hm_frames, adj_max)


def idx_at_fa(m: dict, max_fa: float) -> int:
    ok = np.flatnonzero(m["fa_per_tile"] <= max_fa)
    return int(ok[0]) if len(ok) else len(THRESHOLDS) - 1


def main() -> None:
    ds = np.load(DATA / "wisard.npz")
    boxes, counts = ds["boxes"], ds["counts"]
    n_tiles = len(counts)
    tpf = 24
    n_frames = n_tiles // tpf
    k20 = list(THRESHOLDS).index(0.20)
    report = {}

    print("=" * 105)
    print(f"{'Model':10s} | {'Method':22s} | {'t=0.20 Rec':>10s} {'t=0.20 FA':>10s} {'dRec':>7s} {'dFA%':>7s} | {'@0.5FA Rec (Prec)':>18s}")
    print("-" * 105)

    for key in MODELS:
        cf = CACHE / f"{key}_wisard.npy"
        if not cf.exists():
            continue
        hm = np.load(cf).astype(np.float32).reshape(n_frames, tpf, 40, 40)
        m_raw = metrics(*per_tile_counts(peak_lists(hm.reshape(n_tiles, 40, 40)), boxes, counts))
        raw_r, raw_f = float(m_raw["recall"][k20]), float(m_raw["fa_per_tile"][k20])
        jw_raw = idx_at_fa(m_raw, 0.50)
        print(f"{key:10s} | {'RAW (single frame)':22s} | {raw_r*100:9.1f}% {raw_f:10.3f} {'  0.0':>7s} {'  0%':>7s} | {m_raw['recall'][jw_raw]*100:6.1f}% (P{m_raw['precision'][jw_raw]*100:4.1f}%)")

        # Old fixed 3-frame median
        padded = np.pad(hm, ((1, 1), (0, 0), (0, 0), (0, 0)), mode="edge")
        med = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)
        m_med = metrics(*per_tile_counts(peak_lists(med.reshape(n_tiles, 40, 40)), boxes, counts))
        med_r, med_f = float(m_med["recall"][k20]), float(m_med["fa_per_tile"][k20])
        jw_med = idx_at_fa(m_med, 0.50)
        print(f"{key:10s} | {'Old 3-frame median':22s} | {med_r*100:9.1f}% {med_f:10.3f} {(med_r-raw_r)*100:+6.1f} {(med_f/max(raw_f,1e-6)-1)*100:+6.0f}% | {m_med['recall'][jw_med]*100:6.1f}% (P{m_med['precision'][jw_med]*100:4.1f}%)")

        report[key] = {
            "raw": {"t020_rec": raw_r, "t020_fa": raw_f, "at_05fa_rec": float(m_raw["recall"][jw_raw])},
            "fixed_median": {"t020_rec": med_r, "t020_fa": med_f, "drec_pts": (med_r - raw_r) * 100, "at_05fa_rec": float(m_med["recall"][jw_med])},
            "spatial_2of3": {},
        }

        for r in RADII:
            tr = spatial_2of3(hm, r)
            m_tr = metrics(*per_tile_counts(peak_lists(tr.reshape(n_tiles, 40, 40)), boxes, counts))
            tr_r, tr_f = float(m_tr["recall"][k20]), float(m_tr["fa_per_tile"][k20])
            jw_tr = idx_at_fa(m_tr, 0.50)
            name = f"Spatial 2of3 R={r} ({r*4}px)"
            print(f"{key:10s} | {name:22s} | {tr_r*100:9.1f}% {tr_f:10.3f} {(tr_r-raw_r)*100:+6.1f} {(tr_f/max(raw_f,1e-6)-1)*100:+6.0f}% | {m_tr['recall'][jw_tr]*100:6.1f}% (P{m_tr['precision'][jw_tr]*100:4.1f}%)")
            report[key]["spatial_2of3"][f"R{r}"] = {
                "radius_px": r * 4,
                "t020_rec": tr_r,
                "t020_fa": tr_f,
                "drec_pts": round((tr_r - raw_r) * 100, 2),
                "dfa_pct": round((tr_f / max(raw_f, 1e-6) - 1) * 100, 1),
                "at_05fa_rec": float(m_tr["recall"][jw_tr]),
                "at_05fa_prec": float(m_tr["precision"][jw_tr]),
            }
        print("-" * 105)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wisard_tracker_1201.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
