#!/usr/bin/env python3
"""07:00 Girdap — Zero-Touch Cross-Domain (SARD test) + Cheap ESP32-ISP Stress Benchmark.

Evaluates FN_HSD (75K), FV_HSD (191K), Scout-Wide v2 (75K), and Verifier-75K (75K)
on NEVER-TOUCHED D:\datasets\sard_tiles\test.npz under:
  1) Clean images
  2) Cheap ESP32 camera ISP degradation (JPEG Q=45, radial vignette, low-DR clip, slight box blur)
and on karst_neg (1,920 0-human tiles) under both Clean and ESP32-ISP.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import tensorflow as tf

WORKSPACE = Path("/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM")
SARD_TEST = Path("/mnt/d/datasets/sard_tiles/test.npz")
KARST_NEG = Path("/mnt/d/datasets/karst_neg/neg.npz")
OUT_JSON = Path("/mnt/d/night_1231/crossdomain_isp_bench.json")

MODELS = {
    "FN_HSD_75K": WORKSPACE / "voxocr" / "artifacts_FN_HSD_1124" / "voxhod_qat_int8.tflite",
    "FV_HSD_191K": WORKSPACE / "voxocr" / "artifacts_FV_HSD_1124" / "voxhod_qat_int8.tflite",
    "ScoutWide_v2_75K": Path("/mnt/d/night_1231/scout_wide_v2/voxhod_qat_int8.tflite"),
    "Verifier_75K": Path("/mnt/d/night_1231/verifier_75k/voxhod_qat_int8.tflite"),
}

STRIDE = 4
_YN, _XN = np.mgrid[-1.0:1.0:160j, -1.0:1.0:160j]
VIG_MASK = np.clip(1.0 - 0.25 * (_XN ** 2 + _YN ** 2), 0.65, 1.0).astype(np.float32)[..., None]


def degrade_esp32_isp(imgs: np.ndarray) -> np.ndarray:
    """Deterministic cheap ESP32 CMOS/ISP degradation: blur + vignette + low-DR + JPEG Q=45."""
    out = np.empty_like(imgs)
    for i, arr in enumerate(imgs):
        im = Image.fromarray(arr).filter(ImageFilter.BoxBlur(0.6))
        f = np.asarray(im, dtype=np.float32) / 255.0
        f = f * VIG_MASK
        f = np.clip((f - 0.06) / 0.86, 0.0, 1.0)
        buf = io.BytesIO()
        Image.fromarray(np.round(f * 255.0).astype(np.uint8)).save(buf, format="JPEG", quality=45)
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return out


class TFLiteRunner:
    def __init__(self, path: Path):
        self.itp = tf.lite.Interpreter(model_path=str(path), num_threads=3)
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.out = self.itp.get_output_details()[0]
        self.in_scale, self.in_zp = self.inp["quantization"]
        self.out_scale, self.out_zp = self.out["quantization"]

    def predict_batch(self, imgs: np.ndarray) -> np.ndarray:
        n = len(imgs)
        outs = np.empty((n, 40, 40), dtype=np.float32)
        for i, arr in enumerate(imgs):
            x_q = np.clip(np.round(((arr.astype(np.float32) / 127.5) - 1.0) / self.in_scale + self.in_zp), -128, 127).astype(np.int8)[None]
            self.itp.set_tensor(self.inp["index"], x_q)
            self.itp.invoke()
            y_q = self.itp.get_tensor(self.out["index"])[0, :, :, 0]
            outs[i] = np.clip((y_q.astype(np.float32) - self.out_zp) * self.out_scale, 0.0, 1.0)
        return outs


def score_tiles(heats: np.ndarray, boxes: np.ndarray, counts: np.ndarray, thrs=(0.35, 0.45, 0.55, 0.65)):
    offsets = np.concatenate([[0], np.cumsum(counts)])
    n = len(heats)
    res = {}
    for thr in thrs:
        tp = pred = people = 0
        for i in range(n):
            h = heats[i]
            gt = boxes[offsets[i]:offsets[i + 1]]
            people += len(gt)
            pad = np.pad(h, 1, mode="constant", constant_values=0.0)
            is_max = (
                (h >= pad[:-2, :-2]) & (h >= pad[:-2, 1:-1]) & (h >= pad[:-2, 2:]) &
                (h >= pad[1:-1, :-2]) & (h >= pad[1:-1, 2:]) &
                (h >= pad[2:, :-2]) & (h >= pad[2:, 1:-1]) & (h >= pad[2:, 2:]) &
                (h >= thr)
            )
            ys, xs = np.where(is_max)
            order = np.argsort(-h[ys, xs])
            centres = [((xs[k] + 0.5) * STRIDE, (ys[k] + 0.5) * STRIDE) for k in order]
            used = np.zeros(len(gt), dtype=bool)
            for cx, cy in centres:
                if len(gt):
                    hit = np.flatnonzero(
                        ~used & (gt[:, 0] - STRIDE <= cx) & (cx <= gt[:, 2] + STRIDE)
                        & (gt[:, 1] - STRIDE <= cy) & (cy <= gt[:, 3] + STRIDE)
                    )
                    if len(hit):
                        gcx = 0.5 * (gt[hit, 0] + gt[hit, 2])
                        gcy = 0.5 * (gt[hit, 1] + gt[hit, 3])
                        best = hit[int(np.argmin((gcx - cx) ** 2 + (gcy - cy) ** 2))]
                        used[best] = True
            tp += int(used.sum())
            pred += len(centres)
        rec = tp / max(people, 1)
        prec = tp / max(pred, 1)
        f1 = 2 * rec * prec / max(rec + prec, 1e-9)
        res[str(thr)] = {
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "fa_per_tile": round((pred - tp) / max(n, 1), 4),
        }
    return res


def main():
    t0 = time.perf_counter()
    st = np.load(SARD_TEST)
    s_imgs, s_boxes, s_counts = st["images"], st["boxes"], st["counts"]
    st.close()
    # Deterministic subsample up to 1,200 tiles for fast 0-GPU completion if huge
    rng = np.random.default_rng(77)
    if len(s_counts) > 1200:
        idx = np.sort(rng.choice(len(s_counts), 1200, replace=False))
        off = np.concatenate([[0], np.cumsum(s_counts)])
        s_imgs = s_imgs[idx]
        s_boxes = np.concatenate([s_boxes[off[i]:off[i + 1]] for i in idx], axis=0)
        s_counts = s_counts[idx]

    kn = np.load(KARST_NEG)["images"]
    k_sub = kn[:600]

    print(f"[BENCH] SARD test tiles={len(s_counts)} (persons={int(s_counts.sum())}), karst_neg={len(k_sub)}", flush=True)
    s_isp = degrade_esp32_isp(s_imgs)
    k_isp = degrade_esp32_isp(k_sub)

    report = {
        "sard_test_tiles": int(len(s_counts)),
        "sard_test_persons": int(s_counts.sum()),
        "karst_neg_tiles": int(len(k_sub)),
        "isp_degradation": "BoxBlur(0.6) + RadialVignette(0.25) + LowDR(0.06..0.92) + JPEG(Q=45)",
        "models": {},
    }

    for name, path in MODELS.items():
        if not path.exists():
            continue
        runner = TFLiteRunner(path)
        h_sc = runner.predict_batch(s_imgs)
        h_si = runner.predict_batch(s_isp)
        h_kc = runner.predict_batch(k_sub)
        h_ki = runner.predict_batch(k_isp)

        sc_res = score_tiles(h_sc, s_boxes, s_counts)
        si_res = score_tiles(h_si, s_boxes, s_counts)
        kc_fp = {str(t): round(float((h_kc.max(axis=(1, 2)) >= t).mean()), 4) for t in (0.45, 0.55, 0.65)}
        ki_fp = {str(t): round(float((h_ki.max(axis=(1, 2)) >= t).mean()), 4) for t in (0.45, 0.55, 0.65)}

        report["models"][name] = {
            "bytes": path.stat().st_size,
            "sard_clean": sc_res,
            "sard_esp32_isp": si_res,
            "karst_clean_fp": kc_fp,
            "karst_esp32_isp_fp": ki_fp,
        }
        print(
            f"[BENCH] {name}: SARD@0.45 clean F1={sc_res['0.45']['f1']} (rec={sc_res['0.45']['recall']}) "
            f"-> ISP F1={si_res['0.45']['f1']} (rec={si_res['0.45']['recall']}) | "
            f"karst@0.65 clean={kc_fp['0.65']} -> ISP={ki_fp['0.65']}",
            flush=True,
        )

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[BENCH] DONE ({report['elapsed_s']}s) -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
