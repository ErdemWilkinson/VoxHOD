#!/bin/bash
# Gym 1.5h validation pipeline (2026-11-23):
#   1. Train HSD2 (seed 2) and HSD3 (seed 3) from existing /root/vox/heat_H_ens/train.npy
#      (25m float + 8m QAT each, same thermal safety as night_1123.sh)
#   2. Sweep HSD2, HSD3 + published nano & v3 on val, test, wisard, nomad_tn_test
#   3. Run paired hierarchical bootstrap: HSD=(HSD,HSD2,HSD3) vs K=(K1L,K2L,K3L)
set -u

WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1123"
ST="$OUT/status_gym.txt"
DATA="/mnt/d/datasets/voxhod_g"
CACHE="/mnt/d/vox_g"
GROUPS="/mnt/d/vox_w/groups.npz"
ENS_HEAT="/root/vox/heat_H_ens/train.npy"
PY="/opt/tfgpu/bin/python"

mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true
export VOX_THREADS=4

say() {
  local msg="$1 ($(date '+%F %T'))"
  echo "$msg" | tee -a "$ST"
}

gpu_temp() {
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%d", $1}'
}

cooldown() {
  local min_sec=${1:-90}
  say "COOLDOWN start (${min_sec}s min, GPU=$(gpu_temp)C)"
  sleep "$min_sec"
  local waited=0
  while true; do
    local t=$(gpu_temp)
    [ -z "$t" ] && break
    [ "$t" -le 64 ] && break
    [ "$waited" -ge 240 ] && break
    sleep 20
    waited=$((waited + 20))
  done
  say "COOLDOWN done (GPU=$(gpu_temp)C)"
}

WATCHDOG_PID=""
start_watchdog() {
  (
    while true; do
      sleep 20
      local t=$(gpu_temp)
      if [ -n "$t" ] && [ "$t" -ge 78 ]; then
        local pids=$(pgrep -f "python.*train.py" || true)
        if [ -n "$pids" ]; then
          echo "THERMAL GUARD: GPU=${t}C >= 78C -> pausing train.py 25s ($(date '+%T'))" >> "$ST"
          kill -STOP $pids 2>/dev/null || true
          sleep 25
          kill -CONT $pids 2>/dev/null || true
        fi
      fi
    done
  ) &
  WATCHDOG_PID=$!
}

cleanup() {
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  local pids=$(pgrep -f "python.*train.py" || true)
  [ -n "$pids" ] && kill -CONT $pids 2>/dev/null || true
}
trap cleanup EXIT

cd /root/vox/scripts || exit 1
start_watchdog
say "GYM VALIDATION START (GPU=$(gpu_temp)C)"

for s in 2 3; do
  NAME="HSD${s}"
  ART="/root/vox/artifacts_${NAME}"
  rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
  say "$NAME START float=25m qat=8m seed=$s"
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_TEACHER_HEAT="$ENS_HEAT" VOX_KD_WEIGHT=1.0 \
    VOX_SEED=$s VOX_DATA=$DATA VOX_ARTIFACTS="$ART" VOX_WIDTH=0.5 VOX_LR=2e-3 VOX_MAX_MINUTES=25 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${NAME}.log" 2>&1
  say "$NAME FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_${NAME}.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
  cooldown 90

  for dev in gpu cpu; do
    [ "$dev" = "cpu" ] && export CUDA_VISIBLE_DEVICES=""
    nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_TEACHER_HEAT="$ENS_HEAT" VOX_KD_WEIGHT=1.0 \
      VOX_SEED=$s VOX_DATA=$DATA VOX_ARTIFACTS="${ART}q" VOX_WIDTH=0.5 VOX_WARM_START="$ART/voxhod.keras" VOX_LR=1e-6 \
      VOX_MAX_MINUTES=0.01 VOX_QAT_MINUTES=8 \
      "$PY" train.py > "$OUT/qat_${NAME}_${dev}.log" 2>&1
    if grep -q "QAT fine-tuning done" "$OUT/qat_${NAME}_${dev}.log"; then
      say "$NAME QAT done on $dev (GPU=$(gpu_temp)C)"
      unset CUDA_VISIBLE_DEVICES
      break
    fi
    say "$NAME QAT failed on $dev"
  done
  unset CUDA_VISIBLE_DEVICES

  DEST="$WIN/voxocr/artifacts_${NAME}_1123"; mkdir -p "$DEST"
  cp "${ART}q/voxhod_qat_int8.tflite" "$ART/history.json" "$OUT/train_${NAME}.log" "$DEST/" 2>/dev/null || true
  cooldown 90
done

# Full sweep including HSD2, HSD3, published nano and v3
say "EVAL START: sweeping HSD2, HSD3, pub_nano, pub_v3"
export CUDA_VISIBLE_DEVICES=""
VOX_THREADS=4 VOX_DATA="$DATA" VOX_SPLITS=val,test,wisard,nomad_tn_test \
  "$PY" threshold_sweep.py "$CACHE" \
  K1L="$WIN/voxocr/artifacts_K1L_1111/voxhod_qat_int8.tflite" \
  HSD="$WIN/voxocr/artifacts_HSD_1123/voxhod_qat_int8.tflite" \
  HSD2="$WIN/voxocr/artifacts_HSD2_1123/voxhod_qat_int8.tflite" \
  HSD3="$WIN/voxocr/artifacts_HSD3_1123/voxhod_qat_int8.tflite" \
  PUB_NANO="$WIN/voxocr/artifacts_nano/voxhod_int8.tflite" \
  PUB_V3="$WIN/voxocr/artifacts_v3/voxhod_qat_int8.tflite" > "$OUT/sweep_gym_1123.txt" 2>&1
say "SWEEP exit=$?"

ARMS_PAIRED=1 "$PY" arms_hier.py "$CACHE" "$DATA" "$GROUPS" K1L \
  K=K1L,K2L,K3L HSD=HSD,HSD2,HSD3 "$OUT/arms_HSD3_vs_K3.json" > "$OUT/arms_HSD3_vs_K3.txt" 2>&1
say "ARMS HSD3 vs K3 exit=$?"

"$PY" arms_hier.py "$CACHE" "$DATA" "$GROUPS" K1L \
  H=H1,H2,H3 HSD=HSD,HSD2,HSD3 "$OUT/arms_HSD3_vs_H3.json" > "$OUT/arms_HSD3_vs_H3.txt" 2>&1
say "ARMS HSD3 vs H3 exit=$?"

say "GYM VALIDATION ALL DONE!"
