#!/bin/bash
# Overnight Autonomous Marathon (2026-11-24, ~6.5h, GPU-safe):
#   Stage 1A: HSD_SOUP (Model Soup on top of HSD1, 55% voxhod_g split, 74.7 KB)
#   Stage 1B: Full 100%-data VoxHOD Nano v2 (FN1-3 -> FN_HSD -> FN_SOUP, 74.7 KB)
#   Stage 2 : Full 100%-data VoxHOD v4 (width=1, ~194 KB: FV1-3 -> FV_HSD -> FV_SOUP)
#   Stage 3 : Full unseen benchmark (HERIDAL test, WiSARD, NOMAD 4000 tiles + WiSARD temporal)
#
# Thermal safety: single lane only, 4 CPU threads, nice 15, cooldown <= 64C between runs,
# and live GPU watchdog pausing train.py for 25s if GPU >= 78C.
set -u

WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1124"
ST="$OUT/status.txt"
DATA_G="/mnt/d/datasets/voxhod_g"
DATA_F="/mnt/d/datasets/voxhod"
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

cd /root/vox/scripts || exit 1
start_watchdog
say "NIGHT 1124 MARATHON START (GPU=$(gpu_temp)C)"

# ==============================================================================
# STAGE 1A: HSD_SOUP (Model Soup on top of HSD1, 55% voxhod_g split, 74.7 KB)
# ==============================================================================
if [ -f /root/vox/artifacts_HSD/voxhod.keras ]; then
  say "STAGE 1A START: HSD_SOUP (3 x 10m branches from HSD1 + soup + 10m QAT)"
  for b in 1 2 3; do
    BNAME="HSDS${b}"
    BART="/root/vox/artifacts_${BNAME}"
    rm -rf "$BART"; mkdir -p "$BART"
    SEED=$((20 + b))
    nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_WARM_START=/root/vox/artifacts_HSD/voxhod.keras \
      VOX_SEED=$SEED VOX_DATA="$DATA_G" VOX_ARTIFACTS="$BART" VOX_WIDTH=0.5 VOX_LR=5e-4 VOX_MAX_MINUTES=10 VOX_QAT_MINUTES=0 \
      "$PY" train.py > "$OUT/train_${BNAME}.log" 2>&1
    say "$BNAME FLOAT exit=$? (GPU=$(gpu_temp)C)"
    cooldown 60
  done

  ART="/root/vox/artifacts_HSD_SOUP"
  rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
  nice -n 15 "$PY" model_soup.py "$DATA_G" "$ART/voxhod.keras" \
    /root/vox/artifacts_HSDS1/voxhod.keras \
    /root/vox/artifacts_HSDS2/voxhod.keras \
    /root/vox/artifacts_HSDS3/voxhod.keras > "$OUT/model_soup_HSD.log" 2>&1
  say "HSD_SOUP build exit=$? $(tail -n 1 "$OUT/model_soup_HSD.log")"
  run_qat "HSD_SOUP" 1 0.5 "$DATA_G" "$ART/voxhod.keras" 10
  DEST="$WIN/voxocr/artifacts_HSD_SOUP_1124"; mkdir -p "$DEST"
  cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$OUT/model_soup_HSD.log" "$DEST/" 2>/dev/null || true
  cooldown 90
else
  say "STAGE 1A SKIPPED: /root/vox/artifacts_HSD/voxhod.keras not found"
fi

# ==============================================================================
# STAGE 1B: Full 100%-data Nano v2 (FN1-3 -> FN_HSD -> FN_SOUP, width=0.5, 74.7 KB)
# ==============================================================================
say "STAGE 1B START: Full 100%-data Nano v2 (FN1-3 -> FN_HSD -> FN_SOUP)"
for s in 1 2 3; do
  NAME="FN${s}"
  ART="/root/vox/artifacts_${NAME}"
  rm -rf "$ART"; mkdir -p "$ART"
  say "$NAME START float=20m seed=$s (100% HERIDAL)"
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_SEED=$s VOX_DATA="$DATA_F" \
    VOX_ARTIFACTS="$ART" VOX_WIDTH=0.5 VOX_LR=2e-3 VOX_MAX_MINUTES=20 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${NAME}.log" 2>&1
  say "$NAME FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_${NAME}.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
  cooldown 90
done

ENS_FN="/root/vox/heat_FN_ens/train.npy"
nice -n 15 "$PY" ensemble_heat.py "$DATA_F" "$ENS_FN" \
  /root/vox/artifacts_FN1/voxhod.keras \
  /root/vox/artifacts_FN2/voxhod.keras \
  /root/vox/artifacts_FN3/voxhod.keras > "$OUT/ensemble_FN.log" 2>&1
say "ENSEMBLE FN exit=$? $(tail -n 1 "$OUT/ensemble_FN.log")"
cooldown 60

ART="/root/vox/artifacts_FN_HSD"
rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
say "FN_HSD START float=30m qat=8m (100% HERIDAL)"
nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_TEACHER_HEAT="$ENS_FN" VOX_KD_WEIGHT=1.0 \
  VOX_SEED=1 VOX_DATA="$DATA_F" VOX_ARTIFACTS="$ART" VOX_WIDTH=0.5 VOX_LR=2e-3 VOX_MAX_MINUTES=30 VOX_QAT_MINUTES=0 \
  "$PY" train.py > "$OUT/train_FN_HSD.log" 2>&1
say "FN_HSD FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_FN_HSD.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
cooldown 90
run_qat "FN_HSD" 1 0.5 "$DATA_F" "$ART/voxhod.keras" 8 "VOX_TEACHER_HEAT=$ENS_FN VOX_KD_WEIGHT=1.0"
DEST="$WIN/voxocr/artifacts_FN_HSD_1124"; mkdir -p "$DEST"
cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$ART/history.json" "$OUT/train_FN_HSD.log" "$DEST/" 2>/dev/null || true
cooldown 90

say "FN_SOUP START: 3 x 8m branches from FN_HSD + soup + 8m QAT"
for b in 1 2 3; do
  BNAME="FNS${b}"
  BART="/root/vox/artifacts_${BNAME}"
  rm -rf "$BART"; mkdir -p "$BART"
  SEED=$((30 + b))
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_WARM_START=/root/vox/artifacts_FN_HSD/voxhod.keras \
    VOX_SEED=$SEED VOX_DATA="$DATA_F" VOX_ARTIFACTS="$BART" VOX_WIDTH=0.5 VOX_LR=5e-4 VOX_MAX_MINUTES=8 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${BNAME}.log" 2>&1
  say "$BNAME FLOAT exit=$? (GPU=$(gpu_temp)C)"
  cooldown 60
done

ART="/root/vox/artifacts_FN_SOUP"
rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
nice -n 15 "$PY" model_soup.py "$DATA_F" "$ART/voxhod.keras" \
  /root/vox/artifacts_FNS1/voxhod.keras \
  /root/vox/artifacts_FNS2/voxhod.keras \
  /root/vox/artifacts_FNS3/voxhod.keras > "$OUT/model_soup_FN.log" 2>&1
say "FN_SOUP build exit=$? $(tail -n 1 "$OUT/model_soup_FN.log")"
run_qat "FN_SOUP" 1 0.5 "$DATA_F" "$ART/voxhod.keras" 8
DEST="$WIN/voxocr/artifacts_FN_SOUP_1124"; mkdir -p "$DEST"
cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$OUT/model_soup_FN.log" "$DEST/" 2>/dev/null || true
cooldown 120

# ==============================================================================
# STAGE 2: Full 100%-data VoxHOD v4 (width=1.0, ~194 KB: FV1-3 -> FV_HSD -> FV_SOUP)
# ==============================================================================
say "STAGE 2 START: Full 100%-data VoxHOD v4 (width=1.0, FV1-3 -> FV_HSD -> FV_SOUP)"
for s in 1 2 3; do
  NAME="FV${s}"
  ART="/root/vox/artifacts_${NAME}"
  rm -rf "$ART"; mkdir -p "$ART"
  say "$NAME START float=25m seed=$s (100% HERIDAL, width=1.0)"
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_SEED=$s VOX_DATA="$DATA_F" \
    VOX_ARTIFACTS="$ART" VOX_WIDTH=1.0 VOX_LR=2e-3 VOX_MAX_MINUTES=25 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${NAME}.log" 2>&1
  say "$NAME FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_${NAME}.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
  cooldown 90
done

ENS_FV="/root/vox/heat_FV_ens/train.npy"
nice -n 15 "$PY" ensemble_heat.py "$DATA_F" "$ENS_FV" \
  /root/vox/artifacts_FV1/voxhod.keras \
  /root/vox/artifacts_FV2/voxhod.keras \
  /root/vox/artifacts_FV3/voxhod.keras > "$OUT/ensemble_FV.log" 2>&1
say "ENSEMBLE FV exit=$? $(tail -n 1 "$OUT/ensemble_FV.log")"
cooldown 60

ART="/root/vox/artifacts_FV_HSD"
rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
say "FV_HSD START float=35m qat=10m (100% HERIDAL, width=1.0)"
nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_TEACHER_HEAT="$ENS_FV" VOX_KD_WEIGHT=1.0 \
  VOX_SEED=1 VOX_DATA="$DATA_F" VOX_ARTIFACTS="$ART" VOX_WIDTH=1.0 VOX_LR=2e-3 VOX_MAX_MINUTES=35 VOX_QAT_MINUTES=0 \
  "$PY" train.py > "$OUT/train_FV_HSD.log" 2>&1
say "FV_HSD FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_FV_HSD.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
cooldown 90
run_qat "FV_HSD" 1 1.0 "$DATA_F" "$ART/voxhod.keras" 10 "VOX_TEACHER_HEAT=$ENS_FV VOX_KD_WEIGHT=1.0"
DEST="$WIN/voxocr/artifacts_FV_HSD_1124"; mkdir -p "$DEST"
cp "${ART}q/voxhod_qat_int8.tflite" "$ART/voxhod.keras" "$ART/history.json" "$OUT/train_FV_HSD.log" "$DEST/" 2>/dev/null || true
cooldown 90

say "FV_SOUP START: 3 x 10m branches from FV_HSD + soup + 10m QAT"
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

# ==============================================================================
# STAGE 3: Full Unseen Benchmark (HERIDAL test, WiSARD, NOMAD 4000 tiles + temporal)
# ==============================================================================
say "STAGE 3 START: Full unseen benchmark on test, wisard, nomad_tn (4000 tiles)"
export CUDA_VISIBLE_DEVICES=""
VOX_THREADS=4 "$PY" /root/vox/scripts/eval_1124.py > "$OUT/benchmark_1124.txt" 2>&1
say "STAGE 3 EVAL exit=$?"
say "NIGHT 1124 MARATHON ALL DONE!"
