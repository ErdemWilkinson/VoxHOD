#!/bin/bash
# BLOCK 3 RECOVERY RUN: VoxHOD-Terra v5 Multi-Domain KD (2026-12-24, Hard Stop 15:30)
# Fix: VOX_BATCH=16 for EfficientNet-B0 Teacher (batch=48 OOM on 6GB VRAM), VOX_BATCH=32 for students.
set +e

WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
PY="/opt/tfgpu/bin/python"
OUT="/mnt/d/night_1224"
ST="$OUT/status.txt"
mkdir -p "$OUT"

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2
export TF_FORCE_GPU_ALLOW_GROWTH=true
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=2
export TF_NUM_INTEROP_THREADS=1
export VOX_THREADS=2

say() { echo "[$(TZ=Europe/Istanbul date '+%F %T')] $1" | tee -a "$ST"; }
notify_ada() { printf '%s' "$1" | curl -s -m 3 -o /dev/null --data-binary @- http://127.0.0.1:47823/mesaj 2>/dev/null || true; }
gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%d",$1}'; }

before_deadline() {
  local limit=${1:-1525}
  local hhmm=$(TZ=Europe/Istanbul date +%H%M)
  local cur=$((10#$hhmm))
  if [ "$cur" -lt "$limit" ]; then return 0; fi
  return 1
}

cooldown() {
  local min_sec=${1:-60}
  say "COOLDOWN start (${min_sec}s min, GPU=$(gpu_temp)C)"
  sleep "$min_sec"
  local waited=0
  while true; do
    local t=$(gpu_temp)
    [ -z "$t" ] && break
    [ "$t" -le 62 ] && break
    [ "$waited" -ge 240 ] && break
    sleep 15
    waited=$((waited + 15))
  done
  say "COOLDOWN done (GPU=$(gpu_temp)C)"
}

WATCHDOG_PID=""
start_watchdog() {
  (
    while true; do
      sleep 10
      local gt=$(gpu_temp)
      local pids=$(pgrep -f "python.*(train_v5_md\.py|threshold_sweep\.py)" || true)
      if [ -n "$gt" ] && [ -n "$pids" ]; then
        if [ "$gt" -ge 82 ]; then
          echo "[$(TZ=Europe/Istanbul date '+%T')] EMERGENCY THERMAL GUARD: GPU=${gt}C >= 82C -> pausing 60s" >> "$ST"
          notify_ada "⚠️ GPU ${gt}°C gördü, 60 sn acil soğuma molası verildi!"
          kill -STOP $pids 2>/dev/null || true
          sleep 60
          kill -CONT $pids 2>/dev/null || true
        elif [ "$gt" -ge 76 ]; then
          echo "[$(TZ=Europe/Istanbul date '+%T')] THERMAL GUARD: GPU=${gt}C >= 76C -> pausing 30s" >> "$ST"
          kill -STOP $pids 2>/dev/null || true
          sleep 30
          while [ "$(gpu_temp)" -gt 66 ]; do sleep 10; done
          kill -CONT $pids 2>/dev/null || true
        fi
      fi
    done
  ) &
  WATCHDOG_PID=$!
}

cleanup() {
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  local pids=$(pgrep -f "python.*(train_v5_md\.py|threshold_sweep\.py)" || true)
  [ -n "$pids" ] && kill -CONT $pids 2>/dev/null || true
}
trap cleanup EXIT

start_watchdog

say "=== BLOCK 3 RECOVERY START: VoxHOD-Terra v5 Multi-Domain KD (Teacher batch=16, Students batch=32, GPU=$(gpu_temp)C) ==="
notify_ada "🔧 Blok 3A Teacher OOM (batch=48) yakalandı -> batch=16 ile VoxHOD-Terra v5 otomatik yeniden başlatıldı!"

export VOX_DATA="/mnt/d/datasets/voxhod_g"
export VOX_EXTRA_LIST="/mnt/d/datasets/sard_tiles/train.npz:/mnt/d/datasets/serbia_neg/neg.npz:/mnt/d/datasets/karst_neg/neg.npz"
export VOX_HEAT_ONLY=1
export VOX_BALANCED_LOSS=1
export VOX_ISP_AUG=1
export VOX_FG_KD=1

# 3A: Multi-Domain EfficientNet-B0 Teacher (35m, AMP fp16 + batch=8 -> safe ~3.3GB VRAM) + export teacher_heat.npy
VOX_AMP=1 VOX_BATCH=8 VOX_ARCH=effb0 VOX_WIDTH=1 VOX_LR=6e-4 VOX_MAX_MINUTES=35 VOX_QAT_MINUTES=0 \
  VOX_ARTIFACTS="$OUT/vox_v5_teacher" \
  VOX_SAVE_TEACHER_HEAT="$OUT/vox_v5_teacher/teacher_heat.npy" \
  $PY "$WIN/voxocr/scripts/train_v5_md.py" > "$OUT/vox_v5_teacher.log" 2>&1
say "BLOCK 3A (VoxHOD v5 Multi-Domain Teacher, AMP batch=8) exit=$?"
cooldown 60

THEAT="$OUT/vox_v5_teacher/teacher_heat.npy"
if [ -f "$THEAT" ] && before_deadline 1430; then
  notify_ada "🧠 VoxHOD v5 Teacher tamamlandı! Nano S1/S2 ve Full S1 FG-KD eğitimine geçiliyor."
  # 3B: Nano (74.7 KB) S1 & S2 (45m float + 12m QAT each)
  for SEED in 1 2; do
    before_deadline 1445 || break
    VOX_BATCH=24 VOX_ARCH=voxhod VOX_WIDTH=0.5 VOX_SEED=$SEED VOX_LR=2e-3 VOX_MAX_MINUTES=45 VOX_QAT_MINUTES=12 \
      VOX_TEACHER_HEAT="$THEAT" VOX_KD_WEIGHT=1.5 \
      VOX_ARTIFACTS="$OUT/vox_v5_nano_s${SEED}" \
      $PY "$WIN/voxocr/scripts/train_v5_md.py" > "$OUT/vox_v5_nano_s${SEED}.log" 2>&1
    say "BLOCK 3B (VoxHOD v5 Nano s${SEED}) exit=$?"
    cooldown 60
  done

  # 3C: Full (191 KB) S1 (55m float + 15m QAT)
  if before_deadline 1450; then
    VOX_BATCH=24 VOX_ARCH=voxhod VOX_WIDTH=1.0 VOX_SEED=1 VOX_LR=2e-3 VOX_MAX_MINUTES=55 VOX_QAT_MINUTES=15 \
      VOX_TEACHER_HEAT="$THEAT" VOX_KD_WEIGHT=1.5 \
      VOX_ARTIFACTS="$OUT/vox_v5_full_s1" \
      $PY "$WIN/voxocr/scripts/train_v5_md.py" > "$OUT/vox_v5_full_s1.log" 2>&1
    say "BLOCK 3C (VoxHOD v5 Full s1) exit=$?"
    cooldown 60
  fi

  # 3D: 4-set Benchmark (HERIDAL val/test + WiSARD + NOMAD empty tiles)
  if before_deadline 1520; then
    VOX_DATA="/mnt/d/datasets/voxhod_g" VOX_SPLITS="val,test,wisard,nomad_tn_test" \
      $PY "$WIN/voxocr/scripts/threshold_sweep.py" "$OUT/vox_v5_sweep" \
        v5_nano_s1="$OUT/vox_v5_nano_s1/voxhod_qat_int8.tflite" \
        v5_nano_s2="$OUT/vox_v5_nano_s2/voxhod_qat_int8.tflite" \
        v5_full_s1="$OUT/vox_v5_full_s1/voxhod_qat_int8.tflite" \
      > "$OUT/vox_v5_sweep.log" 2>&1
    say "BLOCK 3D (VoxHOD v5 4-Set Sweep) exit=$?"
  fi
fi

say "=== BLOCK 3 RECOVERY COMPLETE (GPU=$(gpu_temp)C) ==="
notify_ada "🎉 Blok 3 (VoxHOD-Terra v5) tamamlandı! Final karşılaştırma raporu hazırlanıyor."
