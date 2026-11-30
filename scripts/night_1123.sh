#!/bin/bash
# Overnight 2026-11-23 GPU-safe VoxHOD improvement pipeline:
#   Phase 1: H1, H2, H3 (heat-only + balanced loss, width=0.5 nano, seeds 1-3, 25m float + 8m QAT each)
#   Phase 2: HSD (3-model ensemble self-distillation -> 1 single int8 file, 30m float + 10m QAT)
#   Phase 3: HSOUP (3 warm-started low-LR branches -> weight average + BN recalib -> 10m QAT)
#   Phase 4: threshold_sweep + arms_hier evaluation vs K1L,K2L,K3L baselines
#
# Thermal safety: single lane only, 4 CPU threads, nice 15, cooldown between runs (<=64C),
# and live GPU temperature watchdog (pauses train.py for 25s if GPU >= 78C).
set -u

WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1123"
ST="$OUT/status.txt"
DATA="/mnt/d/datasets/voxhod_g"
CACHE="/mnt/d/vox_g"
GROUPS="/mnt/d/vox_w/groups.npz"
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
  local min_sec=${1:-120}
  local t=$(gpu_temp)
  say "COOLDOWN start (${min_sec}s min, GPU=${t}C)"
  sleep "$min_sec"
  local waited=0
  while true; do
    t=$(gpu_temp)
    [ -z "$t" ] && break
    [ "$t" -le 64 ] && break
    [ "$waited" -ge 300 ] && break
    sleep 20
    waited=$((waited + 20))
  done
  say "COOLDOWN done (GPU=$(gpu_temp)C)"
}

# Background thermal watchdog: pause train.py briefly if GPU reaches >= 78C
WATCHDOG_PID=""
start_watchdog() {
  (
    while true; do
      sleep 20
      t=$(gpu_temp)
      if [ -n "$t" ] && [ "$t" -ge 78 ]; then
        pids=$(pgrep -f "python.*train.py" || true)
        if [ -n "$pids" ]; then
          echo "THERMAL GUARD: GPU=${t}C >= 78C -> pausing train.py for 25s ($(date '+%T'))" >> "$ST"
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
  if [ -n "$WATCHDOG_PID" ]; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
  # Ensure no stopped python process is left behind
  pids=$(pgrep -f "python.*train.py" || true)
  [ -n "$pids" ] && kill -CONT $pids 2>/dev/null || true
}
trap cleanup EXIT

run_qat() {
  local name=$1 seed=$2 src_keras=$3 qat_min=$4 extra_env=${5:-""}
  local art="/root/vox/artifacts_${name}"
  rm -rf "${art}q"
  for dev in gpu cpu; do
    if [ "$dev" = "cpu" ]; then export CUDA_VISIBLE_DEVICES=""; fi
    nice -n 15 env $extra_env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_SEED=$seed VOX_DATA=$DATA \
      VOX_ARTIFACTS="${art}q" VOX_WIDTH=0.5 VOX_WARM_START="$src_keras" VOX_LR=1e-6 \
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
say "NIGHT 1123 PIPELINE START (GPU=$(gpu_temp)C)"

# ==============================================================================
# PHASE 1: H1, H2, H3 (heat-only + balanced loss, 25m float + 8m QAT each)
# ==============================================================================
for s in 1 2 3; do
  NAME="H${s}"
  ART="/root/vox/artifacts_${NAME}"
  rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
  say "$NAME START float=25m qat=8m seed=$s"
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_SEED=$s VOX_DATA=$DATA \
    VOX_ARTIFACTS="$ART" VOX_WIDTH=0.5 VOX_LR=2e-3 VOX_MAX_MINUTES=25 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${NAME}.log" 2>&1
  say "$NAME FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_${NAME}.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
  cooldown 90
  run_qat "$NAME" "$s" "$ART/voxhod.keras" 8
  DEST="$WIN/voxocr/artifacts_${NAME}_1123"; mkdir -p "$DEST"
  cp "${ART}q/voxhod_qat_int8.tflite" "$ART/history.json" "$OUT/train_${NAME}.log" "$DEST/" 2>/dev/null || true
  cooldown 120
done

# ==============================================================================
# PHASE 2: HSD (3-Model Ensemble Self-Distillation -> 1 single int8 file)
# ==============================================================================
say "PHASE 2: Building 3-model ensemble heatmap from H1, H2, H3"
ENS_HEAT="/root/vox/heat_H_ens/train.npy"
nice -n 15 "$PY" ensemble_heat.py "$DATA" "$ENS_HEAT" \
  /root/vox/artifacts_H1/voxhod.keras \
  /root/vox/artifacts_H2/voxhod.keras \
  /root/vox/artifacts_H3/voxhod.keras > "$OUT/ensemble_heat.log" 2>&1
say "ENSEMBLE HEAT exit=$? $(tail -n 1 "$OUT/ensemble_heat.log")"
cooldown 60

ART="/root/vox/artifacts_HSD"
rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
say "HSD START (self-distilled from H1+H2+H3) float=30m qat=10m"
nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_TEACHER_HEAT="$ENS_HEAT" VOX_KD_WEIGHT=1.0 \
  VOX_SEED=1 VOX_DATA=$DATA VOX_ARTIFACTS="$ART" VOX_WIDTH=0.5 VOX_LR=2e-3 VOX_MAX_MINUTES=30 VOX_QAT_MINUTES=0 \
  "$PY" train.py > "$OUT/train_HSD.log" 2>&1
say "HSD FLOAT exit=$? $(grep -E 'Budget|Best val_loss' "$OUT/train_HSD.log" | tr '\n' ' ') (GPU=$(gpu_temp)C)"
cooldown 90
run_qat "HSD" 1 "$ART/voxhod.keras" 10 "VOX_TEACHER_HEAT=$ENS_HEAT VOX_KD_WEIGHT=1.0"
DEST="$WIN/voxocr/artifacts_HSD_1123"; mkdir -p "$DEST"
cp "${ART}q/voxhod_qat_int8.tflite" "$ART/history.json" "$OUT/train_HSD.log" "$DEST/" 2>/dev/null || true
cooldown 120

# ==============================================================================
# PHASE 3: HSOUP (3 warm-started low-LR branches -> weight average + BN recalib -> QAT)
# ==============================================================================
say "PHASE 3: Model Soup (3 branches warm-started from H1, 10m each)"
for b in 1 2 3; do
  BNAME="HS${b}"
  BART="/root/vox/artifacts_${BNAME}"
  rm -rf "$BART"; mkdir -p "$BART"
  SEED=$((10 + b))
  nice -n 15 env VOX_HEAT_ONLY=1 VOX_BALANCED_LOSS=1 VOX_WARM_START=/root/vox/artifacts_H1/voxhod.keras \
    VOX_SEED=$SEED VOX_DATA=$DATA VOX_ARTIFACTS="$BART" VOX_WIDTH=0.5 VOX_LR=5e-4 VOX_MAX_MINUTES=10 VOX_QAT_MINUTES=0 \
    "$PY" train.py > "$OUT/train_${BNAME}.log" 2>&1
  say "$BNAME FLOAT exit=$? (GPU=$(gpu_temp)C)"
  cooldown 60
done

ART="/root/vox/artifacts_HSOUP"
rm -rf "$ART" "${ART}q"; mkdir -p "$ART"
nice -n 15 "$PY" model_soup.py "$DATA" "$ART/voxhod.keras" \
  /root/vox/artifacts_HS1/voxhod.keras \
  /root/vox/artifacts_HS2/voxhod.keras \
  /root/vox/artifacts_HS3/voxhod.keras > "$OUT/model_soup.log" 2>&1
say "MODEL SOUP exit=$? $(tail -n 1 "$OUT/model_soup.log")"
run_qat "HSOUP" 1 "$ART/voxhod.keras" 10
DEST="$WIN/voxocr/artifacts_HSOUP_1123"; mkdir -p "$DEST"
cp "${ART}q/voxhod_qat_int8.tflite" "$OUT/model_soup.log" "$DEST/" 2>/dev/null || true
cooldown 60

# ==============================================================================
# PHASE 4: Full Evaluation (threshold_sweep + arms_hier vs K1L, K2L, K3L)
# ==============================================================================
say "PHASE 4: Evaluating H1, H2, H3, HSD, HSOUP on val,test,wisard,nomad_tn_test"
export CUDA_VISIBLE_DEVICES=""
VOX_THREADS=4 VOX_DATA="$DATA" VOX_SPLITS=val,test,wisard,nomad_tn_test \
  "$PY" threshold_sweep.py "$CACHE" \
  K1L="$WIN/voxocr/artifacts_K1L_1111/voxhod_qat_int8.tflite" \
  H1="$WIN/voxocr/artifacts_H1_1123/voxhod_qat_int8.tflite" \
  H2="$WIN/voxocr/artifacts_H2_1123/voxhod_qat_int8.tflite" \
  H3="$WIN/voxocr/artifacts_H3_1123/voxhod_qat_int8.tflite" \
  HSD="$WIN/voxocr/artifacts_HSD_1123/voxhod_qat_int8.tflite" \
  HSOUP="$WIN/voxocr/artifacts_HSOUP_1123/voxhod_qat_int8.tflite" > "$OUT/sweep_1123.txt" 2>&1
say "SWEEP exit=$?"

ARMS_PAIRED=1 "$PY" arms_hier.py "$CACHE" "$DATA" "$GROUPS" K1L \
  K=K1L,K2L,K3L H=H1,H2,H3 "$OUT/arms_H_vs_K.json" > "$OUT/arms_H_vs_K.txt" 2>&1
say "ARMS H vs K exit=$?"

"$PY" arms_hier.py "$CACHE" "$DATA" "$GROUPS" K1L \
  K=K1L,K2L,K3L SINGLE=HSD,HSOUP "$OUT/arms_single_vs_K.json" > "$OUT/arms_single_vs_K.txt" 2>&1
say "ARMS HSD+HSOUP vs K exit=$?"

say "NIGHT 1123 ALL DONE!"
