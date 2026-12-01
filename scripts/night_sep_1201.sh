#!/bin/bash
# Bonus Morning Run (2026-12-01, RTX 4050 + 78C Watchdog):
#   Test Code-Audit #1 MCU Discovery: VOX_SEP_HEAD=1 + VOX_RELU6=1
#   Replaces the 59M-MAC dense 3x3 Conv2D at 40x40 with Depthwise-Separable Conv!
set -u

WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1201"
ST="$OUT/status_sep.txt"
DATA_F="/mnt/d/datasets/voxhod"
PY="/opt/tfgpu/bin/python"

mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true VOX_THREADS=4

say() { echo "$1 ($(date '+%F %T'))" | tee -a "$ST"; }
gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%d",$1}'; }
cooldown() {
  sleep "${1:-60}"
  local w=0
  while [ $w -lt 240 ]; do
    local t=$(gpu_temp)
    [ -z "$t" ] || [ "$t" -le 64 ] && break
    sleep 20; w=$((w+20))
  done
}

(
  while true; do
    sleep 15
    t=$(gpu_temp)
    if [ -n "$t" ] && [ "$t" -ge 78 ]; then
      pids=$(pgrep -f "python.*train.py" || true)
      if [ -n "$pids" ]; then
        kill -STOP $pids 2>/dev/null || true; sleep 25; kill -CONT $pids 2>/dev/null || true
      fi
    fi
  done
) &
WD=$!
trap 'kill $WD 2>/dev/null || true' EXIT

cp "$WIN/voxocr/scripts/train.py" /root/vox/scripts/train.py
cd /root/vox/scripts || exit 1
say "SEP_HEAD + RELU6 RUN START (GPU=$(gpu_temp)C)"

for cfg in "FN_SEP:0.5:25:8:/root/vox/heat_FN_ens/train.npy" "FV_SEP:1.0:30:10:/root/vox/heat_FV_ens/train.npy"; do
  IFS=':' read -r NAME W FM QM ENS <<< "$cfg"
  ART="/root/vox/artifacts_${NAME}"
  rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
  say "$NAME START float=${FM}m qat=${QM}m width=$W"
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_SEP_HEAD=1 VOX_RELU6=1 \
    VOX_TEACHER_HEAT="$ENS" VOX_KD_WEIGHT=1.0 VOX_SEED=1 VOX_DATA="$DATA_F" \
    VOX_ARTIFACTS="$ART" VOX_WIDTH=$W VOX_LR=2e-3 VOX_MAX_MINUTES=$FM VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${NAME}.log" 2>&1
  say "$NAME FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_${NAME}.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
  cooldown 60
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_SEP_HEAD=1 VOX_RELU6=1 \
    VOX_TEACHER_HEAT="$ENS" VOX_KD_WEIGHT=1.0 VOX_SEED=1 VOX_DATA="$DATA_F" \
    VOX_ARTIFACTS="${ART}q" VOX_WIDTH=$W VOX_WARM_START="$ART/voxhod.keras" \
    VOX_LR=1e-6 VOX_MAX_MINUTES=0.01 VOX_QAT_MINUTES=$QM \
    "$PY" train.py > "$OUT/qat_${NAME}.log" 2>&1
  say "$NAME QAT exit=$? (GPU=$(gpu_temp)C)"
  DEST="$WIN/voxocr/artifacts_${NAME}_1201"; mkdir -p "$DEST"
  cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$DEST/" 2>/dev/null || true
  cooldown 60
done

# Evaluate FN_SEP and FV_SEP on unseen HERIDAL test, WiSARD, NOMAD 4k
CUDA_VISIBLE_DEVICES="" "$PY" - <<'PY' | tee "$OUT/sep_eval_1201.txt"
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM/voxocr/scripts")
from threshold_sweep import THRESHOLDS, heatmaps, metrics, peak_lists, per_tile_counts

WIN = Path("/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM/voxocr")
DATA = Path("/mnt/d/datasets/voxhod")
ds = {s: np.load(DATA / f"{s}.npz") for s in ("test", "wisard", "nomad_tn")}
out = {}
for name in ("FN_SEP", "FV_SEP"):
    p = WIN / f"artifacts_{name}_1201/voxhod_qat_int8.tflite"
    cur = {s: metrics(*per_tile_counts(peak_lists(heatmaps(p, ds[s]["images"])), ds[s]["boxes"], ds[s]["counts"])) for s in ("test", "wisard", "nomad_tn")}
    mt, mw, mn = cur["test"], cur["wisard"], cur["nomad_tn"]
    j80 = int(np.flatnonzero(mt["recall"] >= 0.80)[-1])
    j03 = int(np.flatnonzero(mt["fa_per_tile"] <= 0.30)[0])
    jw05 = int(np.flatnonzero(mw["fa_per_tile"] <= 0.50)[0])
    out[name] = {
        "size_kb": round(p.stat().st_size / 1024.0, 1),
        "fa_at_80rec": float(mt["fa_per_tile"][j80]),
        "prec_at_80rec": float(mt["precision"][j80]),
        "nomad4k_at_80rec": float(mn["fa_per_tile"][j80]),
        "rec_at_03fa": float(mt["recall"][j03]),
        "small_rec_at_03fa": float(mt["small_recall"][j03]),
        "wisard_rec_at_05fa": float(mw["recall"][jw05]),
    }
    print(f"{name:8s} ({out[name]['size_kb']:5.1f}K) | @80%Rec FA={out[name]['fa_at_80rec']:.3f} Prec={out[name]['prec_at_80rec']*100:4.1f}% NOMAD={out[name]['nomad4k_at_80rec']:.2f} | @0.3FA Rec={out[name]['rec_at_03fa']*100:5.1f}% (Sm {out[name]['small_rec_at_03fa']*100:4.1f}%) | WiSARD@0.5FA={out[name]['wisard_rec_at_05fa']*100:5.1f}%")
(WIN / "artifacts_night_1201/sep_eval_1201.json").write_text(json.dumps(out, indent=2))
PY
say "SEP_HEAD + RELU6 ALL DONE!"
printf '%s' 'VoxHOD SEP_HEAD + ReLU6 eğitim & eval bitti! Şimdi ESP32-P4 hız testi geliyor ⚡' | curl -s -m 3 -o /dev/null --data-binary @- http://127.0.0.1:47823/mesaj 2>/dev/null || true
