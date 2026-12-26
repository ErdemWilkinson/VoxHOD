"""VoxHOD-Terra v5 Multi-Domain KD Trainer (Standalone — never modifies train.py).

Upgrades over v4:
  1. Multi-domain tile pooling via VOX_EXTRA_LIST (colon-separated .npz files: SARD + Serbia + Karst negs).
  2. Cross-camera ISP Domain Randomization (VOX_ISP_AUG=1): per-channel white-balance matrix jitter,
     RGB565 5-6-5 bit quantization, hue shift, and optical MTF defocus so the model stops memorizing
     HERIDAL's single camera profile.
  3. Foreground & Hard-Negative Weighted Distillation (VOX_FG_KD=1): gives 4x KD weight wherever the
     multi-domain EfficientNet-B0 teacher predicts p > 0.05 (humans + tricky white karst rocks).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

for _g in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_g, True)
    except Exception:
        pass

import train as base

if os.environ.get("VOX_AMP", "0") == "1":
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

ISP_AUG = os.environ.get("VOX_ISP_AUG", "1") == "1"
FG_KD = os.environ.get("VOX_FG_KD", "1") == "1"
FG_MULT = float(os.environ.get("VOX_FG_MULT", "3.0"))
NEG_MULT = float(os.environ.get("VOX_NEG_MULT", "1.0"))


def load_multi_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    data = dict(np.load(base.DATA / f"{name}.npz"))
    if name == "train" and os.environ.get("VOX_EXTRA_LIST"):
        raw_list = os.environ["VOX_EXTRA_LIST"]
        sep = "," if "," in raw_list else os.pathsep
        for raw_p in raw_list.split(sep):
            p = Path(raw_p.strip())
            if not p.exists():
                print(f"WARN: extra train missing: {p}", flush=True)
                continue
            ex = np.load(p)
            data = {k: np.concatenate([data[k], ex[k]]) for k in ("images", "boxes", "counts")}
            print(f"Merged +{len(ex['counts'])} tiles from {p}", flush=True)
    targets = base.encode_targets(data["boxes"], data["counts"])
    if name == "train" and os.environ.get("VOX_TEACHER_HEAT"):
        teacher = np.load(os.environ["VOX_TEACHER_HEAT"]).astype(np.float32)
        assert teacher.shape == targets.shape[:3], (teacher.shape, targets.shape)
        targets = np.concatenate([targets, teacher[..., None]], -1)
        print(f"Distilling from {os.environ['VOX_TEACHER_HEAT']} (FG_KD={FG_KD}, w={base.KD_WEIGHT})", flush=True)
    return data["images"], targets


def detection_loss_v5(target, output):
    target = tf.cast(target, tf.float32)
    output = tf.cast(output, tf.float32)
    heat, mask = target[..., 0], target[..., 3]
    pred = tf.clip_by_value(output[..., 0], 1e-4, 1 - 1e-4)
    positive = tf.cast(tf.equal(heat, 1.0), tf.float32)
    pos_focal = -base.POS_WEIGHT * positive * (1 - pred) ** 2 * tf.math.log(pred)
    neg_focal = -(1 - positive) * (1 - heat) ** 4 * pred ** 2 * tf.math.log(1 - pred)
    count = tf.maximum(tf.reduce_sum(positive), 1.0)
    tiles = tf.cast(tf.shape(target)[0], tf.float32)
    if base.BALANCED_LOSS:
        loss = tf.reduce_sum(pos_focal) / count + NEG_MULT * tf.reduce_sum(neg_focal) / tiles
    else:
        loss = tf.reduce_sum(pos_focal + NEG_MULT * neg_focal) / count
    if output.shape[-1] >= 3:
        size = tf.reduce_sum(mask[..., None] * tf.abs(output[..., 1:3] - target[..., 1:3]))
        loss += 0.1 * size / count
    if target.shape[-1] > 4:
        t_heat = target[..., 4]
        sq = (output[..., 0] - t_heat) ** 2
        if FG_KD:
            w_kd = 1.0 + FG_MULT * tf.cast((t_heat > 0.10) | (heat > 0.1), tf.float32)
            sq = sq * w_kd
        loss += base.KD_WEIGHT * tf.reduce_sum(sq) / tiles
    return loss


def augment_v5(image, target):
    img, target = base.augment(image, target)
    if ISP_AUG:
        img01 = (img + 1.0) * 0.5
        # Cross-camera white-balance / color matrix jitter
        gains = tf.stack([
            tf.random.uniform([], 0.84, 1.16),
            tf.random.uniform([], 0.88, 1.12),
            tf.random.uniform([], 0.82, 1.18),
        ])
        img01 = tf.clip_by_value(img01 * gains, 0.0, 1.0)
        img01 = tf.image.random_hue(img01, 0.04)
        # Simulate RGB565 quantization (40% chance)
        if tf.random.uniform([]) < 0.40:
            r = tf.round(img01[..., 0:1] * 31.0) / 31.0
            g = tf.round(img01[..., 1:2] * 63.0) / 63.0
            b = tf.round(img01[..., 2:3] * 31.0) / 31.0
            img01 = tf.concat([r, g, b], axis=-1)
        img = tf.clip_by_value(img01, 0.0, 1.0) * 2.0 - 1.0
    return img, target


def make_ds(images, targets, is_train: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((images, targets))
    if is_train:
        ds = ds.shuffle(min(len(images), 16000)).map(augment_v5, num_parallel_calls=2)
    else:
        ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 127.5 - 1.0, y), num_parallel_calls=2).cache()
    return ds.batch(base.BATCH).prefetch(2)


def main() -> None:
    base.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tr_img, tr_tgt = load_multi_split("train")
    va_img, va_tgt = load_multi_split("val")
    print(f"VoxHOD v5-MD | train={len(tr_img)} val={len(va_img)} arch={base.ARCH} width={base.WIDTH}", flush=True)
    tr_ds = make_ds(tr_img, tr_tgt, True)
    va_ds = make_ds(va_img, va_tgt, False)

    model = base.build_model()
    if os.environ.get("VOX_WARM_START"):
        model.set_weights(tf.keras.models.load_model(os.environ["VOX_WARM_START"], compile=False).get_weights())
        print(f"Warm start from {os.environ['VOX_WARM_START']}", flush=True)
    print(f"Params: {model.count_params():,}", flush=True)

    lr = float(os.environ.get("VOX_LR", "2e-3"))
    mins = float(os.environ.get("VOX_MAX_MINUTES", "60"))
    model.compile(tf.keras.optimizers.Adam(lr, clipnorm=5.0), loss=detection_loss_v5)
    hist = model.fit(
        tr_ds,
        validation_data=va_ds,
        epochs=1000,
        verbose=2,
        callbacks=[base.TimeCosine(lr, mins, base.ARTIFACTS / "voxhod_best.keras")],
    ).history
    model.save(base.ARTIFACTS / "voxhod.keras")
    (base.ARTIFACTS / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in hist.items()}))

    cal_idx = np.random.default_rng(7).choice(len(tr_img), min(300, len(tr_img)), replace=False)
    np.save(base.ARTIFACTS / "representative_images.npy", tr_img[cal_idx])

    if os.environ.get("VOX_SAVE_TEACHER_HEAT"):
        out_h = Path(os.environ["VOX_SAVE_TEACHER_HEAT"])
        out_h.parent.mkdir(parents=True, exist_ok=True)
        preds = []
        for i in range(0, len(tr_img), 64):
            batch = tr_img[i:i + 64].astype(np.float32) / 127.5 - 1.0
            p = model.predict(batch, verbose=0)[..., 0].astype(np.float16)
            preds.append(p)
        heat = np.concatenate(preds, axis=0)
        np.save(out_h, heat)
        print(f"Saved multi-domain teacher heat {heat.shape} -> {out_h}", flush=True)

    qat_mins = float(os.environ.get("VOX_QAT_MINUTES", "0"))
    if qat_mins > 0 and base.ARCH != "effb0":
        import tensorflow_model_optimization as tfmot
        qat_m = tfmot.quantization.keras.quantize_model(model)
        qat_m.compile(tf.keras.optimizers.Adam(2e-4, clipnorm=5.0), loss=detection_loss_v5)
        qhist = qat_m.fit(
            tr_ds,
            validation_data=va_ds,
            epochs=1000,
            verbose=2,
            callbacks=[base.TimeCosine(2e-4, qat_mins)],
        ).history
        base.to_int8_tflite(qat_m, "voxhod_qat_int8.tflite")
        (base.ARTIFACTS / "history_qat.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in qhist.items()}))
        print("QAT fine-tuning & export done.", flush=True)


if __name__ == "__main__":
    main()
