# VoxHOD

Tiny full-int8 aerial person detector (`68.7–197 KB`) for drone search and rescue on ESP32-P4, ESP32-S3, and ESP32-C6 microcontrollers.

[Browser Demo](https://huggingface.co/spaces/inviolus/voxhod-demo) · [Terra HF](https://huggingface.co/inviolus/VoxHOD) · [Offshore HF](https://huggingface.co/inviolus/VoxHOD-Offshore) · [Subsea HF (alpha)](https://huggingface.co/inviolus/VoxHOD-Subsea) · [GitHub](https://github.com/ErdemWilkinson/VoxHOD)

## Overview

VoxHOD is a CenterNet-style, anchor-free detector built from scratch with depthwise-separable convolutions and a small FPN. It takes a `160x160x3` RGB nadir tile (`[-1, 1]`) and outputs a `40x40x1` person-center heatmap (heat-only variants) or `40x40x3` (`heat, log_w, log_h`). Detections are 3x3 local maxima above threshold.

- **Production-ready:** `VoxHOD-Offshore FV_SOUP_V2` (`191 KB`, `0.089 FA/tile` at 80% recall, `98.3%` on `8–16 px` swimmers) and `VoxHOD-Terra FN_HSD / FV_SOUP` (`74.7 / 191 KB`).
- **Measured on real silicon:** Verified across ESP32-P4, ESP32-S3 N16R8 + OV5640 (`6.4–6.65 FPS` Nano), and PSRAM-less ESP32-C6 (`XIP Flash`). Not yet flight-tested on a flying drone.

## Model Zoo (Terra — Full-INT8, Static `batch=1`)

Evaluated on the official HERIDAL test split (`3,507` tiles, `372` people), external WiSARD clip (`6,336` tiles), and `4,000` empty NOMAD tiles:

| Model | Size | Output | HERIDAL Test (Rec / Prec / FA) | FA @ 80% Rec | Recall @ 0.3 FA | WiSARD @ 0.5 FA | NOMAD Empty FA | File |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`FV_SOUP` (v4 Full Soup)** | 191.0 KB | `40x40x1` | 81.2% / 26.8% / 0.23 | **0.195** | **81.2%** | 61.3% | **0.81** | `voxhod_v4_soup_int8.tflite` |
| **`FN_HSD` (Nano v2 Self-Distill)** | 74.7 KB | `40x40x1` | 81.7% / 20.8% / 0.33 | 0.225 | 80.9% | **63.3%** | 0.85 | `voxhod_nano_v2_hsd_int8.tflite` |
| **`FN_SOUP` (Nano v2 Soup)** | 74.7 KB | `40x40x1` | 84.7% / 17.3% / — | — | **81.2%** | 63.2% | — | `voxhod_nano_v2_soup_int8.tflite` |
| `FN_SEP` (Nano Sep-Head) | 68.7 KB | `40x40x1` | — | 0.240 | — | 64.8% | — | — |
| `v3` (Full, box+heat) | 197.0 KB | `40x40x3` | — | 0.267 | — | — | — | `voxhod_int8.tflite` |

## Real Silicon Benchmarks (`ESP-IDF v5.3.5`, `esp-tflite-micro`, `-O3`)

| MCU Target | Model | Size | Arena | Mean Latency | Throughput |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **ESP32-P4** (360 MHz, ESP-NN) | `FN_HSD` | 74.7 KB | 211.9 KB | **155.08 ms** | **6.45 FPS** |
| **ESP32-P4** (360 MHz, ESP-NN) | `FV_HSD` | 191.0 KB | 323.4 KB | **335.70 ms** | **2.98 FPS** |
| **ESP32-S3 N16R8** (240 MHz, Octal PSRAM, `esp-nn 1.6.0`) | `FN_SEP` | 68.7 KB | 212.6 KB | **150.38 ms** | **6.65 FPS** |
| **ESP32-S3 N16R8** (240 MHz, Octal PSRAM, `esp-nn 1.6.0`) | `FN_HSD` | 74.7 KB | 211.9 KB | **156.50 ms** | **6.39 FPS** |
| **ESP32-S3** (240 MHz, Quad PSRAM) | `FN_HSD` | 74.7 KB | 223.1 KB | 331.28 ms | 3.02 FPS |
| **ESP32-C6** (160 MHz, XIP Flash, 0 PSRAM) | `FN_SEP` | 68.7 KB | 212.3 KB | 1,256.04 ms | 0.80 FPS |
| **ESP32-C6** (160 MHz, XIP Flash, 0 PSRAM) | `FN_HSD` | 74.7 KB | 211.8 KB | 1,793.90 ms | 0.56 FPS |

## Honest Negative Results & Known Limitations

- **Cross-camera false alarms (NOMAD) & multi-seed variance:** Single-camera HERIDAL training still causes `0.81–1.07 FA/tile` on empty NOMAD terrain. Across 3 seeds, `FA @ 80% Rec` is **`0.292 ± 0.060`** (`mean ± std`) and empty NOMAD FA is **`0.95 ± 0.09`**.
- **ESP32-P4 INT8 vs desktop TFLite LSB discrepancy:** On-device `esp-tflite-micro` parity testing observed **`max_abs_lsb_diff=191/212`** and **`27/163` frame detection deltas** vs desktop TFLite reference (due to ESP-NN kernel rounding/activation accumulation differences); validate thresholds on target silicon before field use.
- **v5 Multi-Domain FG-KD (`train_v5_md.py`, 2026-12-24 — not promoted):** Pooling HERIDAL + SARD + Serbia/Karst negatives with ISP randomization and 4x foreground-weighted distillation raised external `WiSARD` recall by `+9.7 pts` (`62.2% -> 71.9%`), but a short 6-epoch teacher caused severe over-triggering (`HERIDAL test FA 0.330 -> 0.651`, `NOMAD FA 1.073 -> 1.893`). `FN_HSD` and `FV_SOUP` remain the active champions.
- **Subsea (`VoxHOD-Subsea`):** Center-point detection is a poor representation for close-up underwater debris (`16.7%` recall on Lokrum); frozen.

## Reproducibility

```bash
python scripts/prepare_heridal.py <heridal_voc_dir> D:/datasets/voxhod
VOX_DATA=D:/datasets/voxhod VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_WIDTH=0.5 \
  VOX_MAX_MINUTES=90 VOX_QAT_MINUTES=20 python scripts/train.py

# Matched operating-point comparison across splits
VOX_DATA=D:/datasets/voxhod_g VOX_SPLITS=val,test,wisard,nomad_tn_test \
  python scripts/threshold_sweep.py sweep/ ref=voxhod_nano_v2_hsd_int8.tflite cand=cand.tflite
```

## License

Code: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)). Terra weights: `CC BY 4.0` (derived from HERIDAL `CC BY 3.0`); see [MODEL_LICENSE.md](MODEL_LICENSE.md).
