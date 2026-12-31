#!/usr/bin/env python3
"""Low-RAM Streaming Trainer + FV_HSD Teacher KD + Cheap ESP32 Camera ISP Augmentation.

Zero C:\ disk drop (streaming generator + mmap teacher_heat.npy + bounded shuffle(256)).
Exact same 74.7 KB (211.9 KB P4 arena) architecture as FN_HSD / Scout-Wide.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

WIN_ROOT = Path("/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM")
sys.path.insert(0, str(WIN_ROOT / "voxocr" / "scripts"))
import train as stock  # noqa: E402

TILE = stock.TILE
STRIDE = stock.STRIDE
GRID = stock.GRID
DATA = stock.DATA
ARTIFACTS = stock.ARTIFACTS
BATCH = stock.BATCH
ISP_AUG = os.environ.get("VOX_ISP_AUG", "1") == "1"
TEACHER_PATH = os.environ.get("VOX_TEACHER_HEAT", "")

YY, XX = np.mgrid[0:GRID, 0:GRID]
# Precomputed radial vignette mask for cheap lens simulation
_YN, _XN = np.mgrid[-1.0:1.0:complex(TILE), -1.0:1.0:complex(TILE)]
VIGNETTE_R2 = tf.constant((_XN ** 2 + _YN ** 2).astype(np.float32)[..., None])


def encode_one(boxes: np.ndarray) -> np.ndarray:
    target = np.zeros((GRID, GRID, 4), dtype=np.float32)
    for x0, y0, x1, y1 in boxes:
        w = max(float(x1 - x0), 1.0) / STRIDE
        h = max(float(y1 - y0), 1.0) / STRIDE
        cx = max(0, min(int((x0 + x1) / 2.0 / STRIDE), GRID - 1))
        cy = max(0, min(int((y0 + y1) / 2.0 / STRIDE), GRID - 1))
        sigma = max(0.5, min(w, h) / 3.0)
        g = np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
        target[:, :, 0] = np.maximum(target[:, :, 0], g)
        target[cy, cx] = [1.0, np.log(w), np.log(h), 1.0]
    return target


def augment_with_isp(image, target):
    """Standard VoxHOD nadir aug + realistic cheap ESP32 camera ISP degradations."""
    if ISP_AUG and tf.random.uniform([]) < 0.55:
        # 1) Cheap camera JPEG compression artifacts (Q=38..78)
        image = tf.image.random_jpeg_quality(image, 38, 78)

    image, target = stock.augment(image, target)

    if ISP_AUG:
        # 2) Lens vignette (corners darker by 10-30%)
        if tf.random.uniform([]) < 0.40:
            strength = tf.random.uniform([], 0.08, 0.28)
            img01 = (image + 1.0) * 0.5
            img01 = img01 * tf.clip_by_value(1.0 - strength * VIGNETTE_R2, 0.65, 1.0)
            image = img01 * 2.0 - 1.0
        # 3) Narrow dynamic range / highlight-shadow clipping (cheap CMOS)
        if tf.random.uniform([]) < 0.35:
            lo = tf.random.uniform([], -0.95, -0.78)
            hi = tf.random.uniform([], 0.78, 0.95)
            image = tf.clip_by_value(image, lo, hi)
            image = (image - lo) / (hi - lo) * 2.0 - 1.0
    return tf.clip_by_value(image, -1.0, 1.0), target


def make_stream_ds(npz_path: Path, is_train: bool, teacher_npy: str = "", seed: int = 1231):
    raw = np.load(npz_path)
    images = raw["images"]
    boxes = raw["boxes"]
    counts = raw["counts"]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    n = len(counts)
    raw.close()

    use_kd = bool(is_train and teacher_npy and Path(teacher_npy).exists())
    teacher = np.load(teacher_npy, mmap_mode="r") if use_kd else None
    if use_kd:
        assert len(teacher) == n, (len(teacher), n)
        print(f"[LOWRAM-KD] Streaming teacher distillation from {teacher_npy} (KD_WEIGHT={stock.KD_WEIGHT})", flush=True)

    out_ch = 5 if use_kd else 4

    def gen_finite():
        rng = np.random.default_rng(int(time.time() * 1000) % (2**31 - 1) if is_train else seed)
        order = rng.permutation(n) if is_train else np.arange(n)
        for idx in order:
            s, e = int(offsets[idx]), int(offsets[idx + 1])
            tgt = encode_one(boxes[s:e])
            if use_kd:
                th = teacher[idx].astype(np.float32)[..., None]
                tgt = np.concatenate([tgt, th], axis=-1)
            yield images[idx], tgt

    sig = (
        tf.TensorSpec(shape=(TILE, TILE, 3), dtype=tf.uint8),
        tf.TensorSpec(shape=(GRID, GRID, out_ch), dtype=tf.float32),
    )
    ds = tf.data.Dataset.from_generator(gen_finite, output_signature=sig)
    if is_train:
        ds = ds.shuffle(256, reshuffle_each_iteration=True)
        ds = ds.map(augment_with_isp, num_parallel_calls=2)
    else:
        ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 127.5 - 1.0, y), num_parallel_calls=2)
    ds = ds.batch(BATCH).prefetch(2)
    return ds, images, n


class TelemetryCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        st = os.statvfs("/mnt/c")
        c_free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
        print(f"  [TELEM] epoch={epoch + 1} loss={logs.get('loss', 0):.4f} val_loss={logs.get('val_loss', 0):.4f} C_free={c_free_gb:.2f}GB", flush=True)


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("VOX_SEED", "1231"))
    lr = float(os.environ.get("VOX_LR", "4e-4"))
    max_minutes = float(os.environ.get("VOX_MAX_MINUTES", "55"))
    qat_minutes = float(os.environ.get("VOX_QAT_MINUTES", "15"))

    train_ds, train_images, n_train = make_stream_ds(DATA / "train.npz", is_train=True, teacher_npy=TEACHER_PATH, seed=seed)
    val_ds, _, n_val = make_stream_ds(DATA / "val.npz", is_train=False, teacher_npy="", seed=seed)
    print(f"[LOWRAM-KD] Train={n_train}, Val={n_val}, ISP_AUG={ISP_AUG}, KD={bool(TEACHER_PATH)}", flush=True)

    model = stock.build_model()
    if os.environ.get("VOX_WARM_START"):
        model.set_weights(tf.keras.models.load_model(os.environ["VOX_WARM_START"], compile=False).get_weights())
        print(f"[LOWRAM-KD] Warm start from {os.environ['VOX_WARM_START']}", flush=True)
    print(f"[LOWRAM-KD] Parameters: {model.count_params():,}", flush=True)

    model.compile(tf.keras.optimizers.Adam(lr, clipnorm=5.0), loss=stock.detection_loss)
    cb = [
        stock.TimeCosine(lr, max_minutes, save_best_to=ARTIFACTS / "voxhod_best.keras"),
        TelemetryCallback(),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=1000, verbose=2, callbacks=cb).history
    model.save(ARTIFACTS / "voxhod.keras")
    (ARTIFACTS / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in history.items()}))

    cal_idx = np.random.default_rng(7).choice(len(train_images), min(300, len(train_images)), replace=False)
    np.save(ARTIFACTS / "representative_images.npy", train_images[cal_idx])
    stock.to_int8_tflite(model, "voxhod_int8.tflite")
    gc.collect()

    if qat_minutes > 0:
        try:
            import tensorflow_model_optimization as tfmot
            qat_model = tfmot.quantization.keras.quantize_model(model)
            qat_model.compile(tf.keras.optimizers.Adam(2e-4, clipnorm=5.0), loss=stock.detection_loss)
            qat_cb = [stock.TimeCosine(2e-4, qat_minutes), TelemetryCallback()]
            qat_hist = qat_model.fit(train_ds, validation_data=val_ds, epochs=1000, verbose=2, callbacks=qat_cb).history
            stock.to_int8_tflite(qat_model, "voxhod_qat_int8.tflite")
            (ARTIFACTS / "history_qat.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in qat_hist.items()}))
            print("[LOWRAM-KD] QAT fine-tuning done.", flush=True)
        except Exception as err:
            print(f"[LOWRAM-KD] QAT skipped: {type(err).__name__}: {err}", flush=True)
            ptq = ARTIFACTS / "voxhod_int8.tflite"
            if ptq.exists():
                (ARTIFACTS / "voxhod_qat_int8.tflite").write_bytes(ptq.read_bytes())


if __name__ == "__main__":
    main()
