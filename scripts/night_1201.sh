#!/bin/bash
# Overnight Autonomous Run (2026-12-01, RTX 4050 + 78C Thermal Watchdog):
#   Stage 1: Missing FV_SOUP (3 x 10m branches from FV_HSD -> model_soup -> 10m QAT -> eval_1124)
#   Stage 2: 3-seed CI for FN_HSD (seeds 2, 3) & FV_HSD (seeds 2, 3) on 100% HERIDAL
#
# Thermal safety: single lane, VOX_THREADS=4, nice -n 15, cooldown <= 64C between runs,
# live GPU watchdog pausing train.py for 25s whenever GPU >= 78C.
set -u

WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1201"
OUT1124="$WIN/voxocr/artifacts_night_1124"
ST="$OUT/status.txt"
DATA_F="/mnt/d/datasets/voxhod"
PY="/opt/tfgpu/bin/python"

mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true
export VOX_THREADS=4

say() {
  local msg="$1 ($(date '+%F %T'))"
  echo "$msg" | tee -a "$ST"
}

notify_ada() {
  printf '%s' "$1" | curl -s -m 3 -o /dev/null --data-binary @- http://127.0.0.1:47823/mesaj 2>/dev/null || true
}

gpu_temp() {
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%d", $1}'
}

cooldown() {
  local min_sec=${1:-75}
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
      sleep 15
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

run_qat() {
  local name=$1 seed=$2 width=$3 data_dir=$4 src_keras=$5 qat_min=$6 extra_env=${7:-""}
  local art="/root/vox/artifacts_${name}"
  rm -rf "${art}q"
  for dev in gpu cpu; do
    [ "$dev" = "cpu" ] && export CUDA_VISIBLE_DEVICES=""
    nice -n 15 env $extra_env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_SEED=$seed VOX_DATA="$data_dir" \
      VOX_ARTIFACTS="${art}q" VOX_WIDTH=$width VOX_WARM_START="$src_keras" VOX_LR=1e-6 \
      VOX_MAX_MINUTES=0.01 VOX_QAT_MINUTES=$qat_min \
      "$PY" /root/vox/scripts/train.py > "$OUT/qat_${name}_${dev}.log" 2>&1
    if grep -q "QAT fine-tuning done" "$OUT/qat_${name}_${dev}.log"; then
      say "$name QAT done on $dev (GPU=$(gpu_temp)C)"
      unset CUDA_VISIBLE_DEVICES
      return 0
    fi
    say "$name QAT failed on $dev"
  done
  unset CUDA_VISIBLE_DEVICES
  return 1
}

# Sync latest eval_1124.py into /root/vox/scripts
cp "$WIN/voxocr/scripts/eval_1124.py" /root/vox/scripts/eval_1124.py 2>/dev/null || true

cd /root/vox/scripts || exit 1
start_watchdog
say "NIGHT 1201 VOXHOD MARATHON START (GPU=$(gpu_temp)C)"
notify_ada "Gece maratonu başladı! 78°C termal koruma aktif 🛡️🚀"

# ==============================================================================
# STAGE 1: Complete Missing FV_SOUP (full v4 Model Soup)
# ==============================================================================
if [ ! -f "$WIN/voxocr/artifacts_FV_SOUP_1124/voxhod_qat_int8.tflite" ]; then
  say "STAGE 1 START: FV_SOUP (3 x 10m branches from FV_HSD + soup + 10m QAT)"
  for b in 1 2 3; do
    BNAME="FVS${b}"
    BART="/root/vox/artifacts_${BNAME}"
    rm -rf "$BART"; mkdir -p "$BART"
    SEED=$((40 + b))
    nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_WARM_START=/root/vox/artifacts_FV_HSD/voxhod.keras \
      VOX_SEED=$SEED VOX_DATA="$DATA_F" VOX_ARTIFACTS="$BART" VOX_WIDTH=1.0 VOX_LR=5e-4 VOX_MAX_MINUTES=10 VOX_QAT_MINUTES=0 \
      "$PY" train.py > "$OUT/train_${BNAME}.log" 2>&1
    say "$BNAME FLOAT exit=$? (GPU=$(gpu_temp)C)"
    cooldown 60
  done

  ART="/root/vox/artifacts_FV_SOUP"
  rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
  nice -n 15 "$PY" model_soup.py "$DATA_F" "$ART/voxhod.keras" \
    /root/vox/artifacts_FVS1/voxhod.keras \
    /root/vox/artifacts_FVS2/voxhod.keras \
    /root/vox/artifacts_FVS3/voxhod.keras > "$OUT/model_soup_FV.log" 2>&1
  say "FV_SOUP build exit=$? $(tail -n 1 "$OUT/model_soup_FV.log")"
  run_qat "FV_SOUP" 1 1.0 "$DATA_F" "$ART/voxhod.keras" 10
  DEST="$WIN/voxocr/artifacts_FV_SOUP_1124"; mkdir -p "$DEST"
  cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$OUT/model_soup_FV.log" "$DEST/" 2>/dev/null || true
  cooldown 60
fi

# Re-run eval_1124 to fill FV_SOUP row
say "STAGE 1B: Running eval_1124.py with FV_SOUP filled"
CUDA_VISIBLE_DEVICES="" VOX_REPO="$WIN/voxocr" VOX_OUT="$OUT1124" VOX_THREADS=4 \
  "$PY" "$WIN/voxocr/scripts/eval_1124.py" > "$OUT1124/benchmark_1124.txt" 2>&1
say "eval_1124 exit=$? $(grep 'FV_SOUP' "$OUT1124/benchmark_1124.txt" | head -n 1)"
notify_ada "VoxHOD FV_SOUP tamamlandı ve benchmark tablosu doldu! 🎯"

# ==============================================================================
# STAGE 2: 3-Seed CI for FN_HSD (seeds 2, 3) & FV_HSD (seeds 2, 3)
# ==============================================================================
ENS_FN="/root/vox/heat_FN_ens/train.npy"
ENS_FV="/root/vox/heat_FV_ens/train.npy"

for s in 2 3; do
  NAME="FN_HSD_S${s}"
  ART="/root/vox/artifacts_${NAME}"
  rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
  say "$NAME START float=25m qat=8m seed=$s"
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_TEACHER_HEAT="$ENS_FN" VOX_KD_WEIGHT=1.0 \
    VOX_SEED=$s VOX_DATA="$DATA_F" VOX_ARTIFACTS="$ART" VOX_WIDTH=0.5 VOX_LR=2e-3 VOX_MAX_MINUTES=25 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${NAME}.log" 2>&1
  say "$NAME FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_${NAME}.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
  cooldown 75
  run_qat "$NAME" $s 0.5 "$DATA_F" "$ART/voxhod.keras" 8 "VOX_TEACHER_HEAT=$ENS_FN VOX_KD_WEIGHT=1.0"
  DEST="$WIN/voxocr/artifacts_${NAME}_1201"; mkdir -p "$DEST"
  cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$ART/history.json" "$DEST/" 2>/dev/null || true
  cooldown 75
done
notify_ada "VoxHOD FN_HSD (75 KB) 3-seed eğitimleri bitti! 🔥"

for s in 2 3; do
  NAME="FV_HSD_S${s}"
  ART="/root/vox/artifacts_${NAME}"
  rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
  say "$NAME START float=30m qat=10m seed=$s"
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_TEACHER_HEAT="$ENS_FV" VOX_KD_WEIGHT=1.0 \
    VOX_SEED=$s VOX_DATA="$DATA_F" VOX_ARTIFACTS="$ART" VOX_WIDTH=1.0 VOX_LR=2e-3 VOX_MAX_MINUTES=30 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${NAME}.log" 2>&1
  say "$NAME FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_${NAME}.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
  cooldown 75
  run_qat "$NAME" $s 1.0 "$DATA_F" "$ART/voxhod.keras" 10 "VOX_TEACHER_HEAT=$ENS_FV VOX_KD_WEIGHT=1.0"
  DEST="$WIN/voxocr/artifacts_${NAME}_1201"; mkdir -p "$DEST"
  cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$ART/history.json" "$DEST/" 2>/dev/null || true
  cooldown 75
done

say "NIGHT 1201 VOXHOD 3-SEED MARATHON DONE! (GPU=$(gpu_temp)C)"
notify_ada "VoxHOD FV_HSD (191 KB) 3-seed eğitimleri de tamamlandı! 🎉"
