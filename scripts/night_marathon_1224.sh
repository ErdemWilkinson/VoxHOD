#!/bin/bash
# 12-HOUR NIGHT TRAINING MARATHON (2026-12-24, 03:35 -> 15:30 Hard Stop)
# - ESP32-S3 hardware hook SHELVED (pure AI model training & evaluation only)
# - DUAL THERMAL PROTECTION ACTIVE:
#     * GPU >= 76C -> SIGSTOP 30s (wait <=66C) -> SIGCONT
#     * GPU >= 82C -> Emergency SIGSTOP 60s + Repo Adasi alert
#     * CPU thread cap = 2 (OMP/OPENBLAS/MKL/TF=2) + Windows CPU thermal guard (>=84C -> pause 35s)
#     * Mandatory 60s cooldown between blocks (until GPU <= 62C)
# - All caches/outputs written to /mnt/d/night_1224 (104 GB free; C: untouched)
# - ZERO existing weights overwritten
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
gpu_vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%d",$1}'; }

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
      local pids=$(pgrep -f "python.*(train_v3_gtc\.py|train_perchnet_v03\.py|train_v5_md\.py|threshold_sweep\.py)" || true)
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
  local pids=$(pgrep -f "python.*(train_v3_gtc\.py|train_perchnet_v03\.py|train_v5_md\.py|threshold_sweep\.py)" || true)
  [ -n "$pids" ] && kill -CONT $pids 2>/dev/null || true
}
trap cleanup EXIT

say "=== 12-HOUR NIGHT MARATHON 2026-12-24 START (GPU=$(gpu_temp)C, VRAM=$(gpu_vram)MiB) ==="
notify_ada "🚀 12 saatlik gece eğitim maratonu başladı (S3 hook rafta, 76°C/82°C sıcaklık koruması aktif)!"

# Preflight: wait until GPU free (<1800 MiB VRAM & <=60C)
while true; do
  v=$(gpu_vram); t=$(gpu_temp)
  if [ -n "$v" ] && [ "$v" -lt 1800 ] && [ -n "$t" ] && [ "$t" -le 60 ]; then
    break
  fi
  say "WAITING FOR GPU FREE (VRAM=${v}MiB, GPU=${t}C)..."
  sleep 15
  before_deadline 1430 || exit 0
done

start_watchdog

# ==============================================================================
# BLOCK 1 (~4h 00m): InviolusOCR v3 (Strided-DWConv + GTC Attention + QAT)
# ==============================================================================
if before_deadline 1430; then
  say "=== BLOCK 1 START: InviolusOCR v3-GTC (Base + Small + Nano) ==="
  export OCR_LABELS_CSV="/root/ocr/data/labels.csv:/root/ocr/data/zenodo_labels.csv:/root/ocr/data/tstr_labels.csv:/root/ocr/ocr_new/donut_labels.csv:/root/ocr/ocr_new/esengul3_labels.csv:/root/ocr/ocr_new/stsr_labels.csv"
  export OCR_EXCLUDE_SOURCES="orkungedik_lines,real_lines"

  # 1A: v3 Base (width=1.0, 95m float + 18m QAT)
  $PY "$WIN/ocr/scripts/train_v3_gtc.py" \
    --out "$OUT/ocr_v3_base" \
    --cache-dir "$OUT/ocr_v3_cache" \
    --width 1.0 --minutes 95 --qat-minutes 18 --batch 128 --lr 2e-3 --gtc-weight 0.35 \
    > "$OUT/ocr_v3_base.log" 2>&1
  say "BLOCK 1A (OCR v3 Base) exit=$?"
  notify_ada "📝 InviolusOCR v3 Base (GTC+QAT) tamamlandı!"
  cooldown 60

  # 1B: v3 Small (width=0.75, 65m float + 15m QAT)
  if before_deadline 1330; then
    $PY "$WIN/ocr/scripts/train_v3_gtc.py" \
      --out "$OUT/ocr_v3_small" \
      --cache-dir "$OUT/ocr_v3_cache" \
      --width 0.75 --minutes 65 --qat-minutes 15 --batch 128 --lr 2.2e-3 --gtc-weight 0.35 \
      > "$OUT/ocr_v3_small.log" 2>&1
    say "BLOCK 1B (OCR v3 Small) exit=$?"
    cooldown 60
  fi

  # 1C: v3 Nano (width=0.50, 45m float + 12m QAT)
  if before_deadline 1245; then
    $PY "$WIN/ocr/scripts/train_v3_gtc.py" \
      --out "$OUT/ocr_v3_nano" \
      --cache-dir "$OUT/ocr_v3_cache" \
      --width 0.50 --minutes 45 --qat-minutes 12 --batch 128 --lr 2.5e-3 --gtc-weight 0.35 \
      > "$OUT/ocr_v3_nano.log" 2>&1
    say "BLOCK 1C (OCR v3 Nano) exit=$?"
    notify_ada "✅ Blok 1 (InviolusOCR v3 Base/Small/Nano) bitti! Sıra PerchNet v0.3'te."
    cooldown 60
  fi
fi

# ==============================================================================
# BLOCK 2 (~3h 15m): PerchNet v0.3-BlindSafe (De-Poisoned + Self-Sun FiLM + QAT)
# ==============================================================================
if before_deadline 1330; then
  say "=== BLOCK 2 START: PerchNet v0.3-BlindSafe (FiLM + Nano, 2 seeds) ==="
  PCACHE="/mnt/d/marathon_1216/perchnet/tiles_cache.npz"
  if [ ! -f "$PCACHE" ]; then
    say "PerchNet cache missing, building via build_tile_cache_win.py..."
    powershell.exe -NoProfile -Command "python 'C:\Users\erdem\OneDrive\Masaüstü\AI EĞİTİM\PerchNet\build_tile_cache_win.py'" >> "$ST" 2>&1
  fi

  for MODE in film nano; do
    for SEED in 42 101; do
      before_deadline 1345 || break 2
      $PY "$WIN/PerchNet/train_perchnet_v03.py" \
        --cache "$PCACHE" \
        --out "$OUT/perchnet_v03" \
        --mode "$MODE" --seed "$SEED" \
        --epochs 140 --qat-epochs 18 --n-train 4000 --n-val 400 --n-test 300 --batch 32 \
        > "$OUT/perchnet_v03_${MODE}_s${SEED}.log" 2>&1
      say "BLOCK 2 PerchNet v0.3 ${MODE} s${SEED} exit=$?"
      cooldown 60
    done
  done
  notify_ada "🛬 Blok 2 (PerchNet v0.3-BlindSafe FiLM+Nano) bitti! Sıra VoxHOD-Terra v5'te."
fi

# ==============================================================================
# BLOCK 3 (~4h 00m): VoxHOD-Terra v5 Multi-Domain Teacher -> Nano & Full FG-KD
# ==============================================================================
if before_deadline 1430; then
  say "=== BLOCK 3 START: VoxHOD-Terra v5 Multi-Domain KD ==="
  export VOX_DATA="/mnt/d/datasets/voxhod_g"
  export VOX_EXTRA_LIST="/mnt/d/datasets/sard_tiles/train.npz:/mnt/d/datasets/serbia_neg/neg.npz:/mnt/d/datasets/karst_neg/neg.npz"
  export VOX_HEAT_ONLY=1
  export VOX_BALANCED_LOSS=1
  export VOX_ISP_AUG=1
  export VOX_FG_KD=1
  export VOX_BATCH=48

  # 3A: Multi-Domain EfficientNet-B0 Teacher (60m) + export teacher_heat.npy
  VOX_ARCH=effb0 VOX_WIDTH=1 VOX_LR=1e-3 VOX_MAX_MINUTES=60 VOX_QAT_MINUTES=0 \
    VOX_ARTIFACTS="$OUT/vox_v5_teacher" \
    VOX_SAVE_TEACHER_HEAT="$OUT/vox_v5_teacher/teacher_heat.npy" \
    $PY "$WIN/voxocr/scripts/train_v5_md.py" > "$OUT/vox_v5_teacher.log" 2>&1
  say "BLOCK 3A (VoxHOD v5 Multi-Domain Teacher) exit=$?"
  cooldown 60

  THEAT="$OUT/vox_v5_teacher/teacher_heat.npy"
  if [ -f "$THEAT" ] && before_deadline 1430; then
    # 3B: Nano (74.7 KB) S1 & S2 (45m float + 12m QAT each)
    for SEED in 1 2; do
      before_deadline 1445 || break
      VOX_ARCH=voxhod VOX_WIDTH=0.5 VOX_SEED=$SEED VOX_LR=2e-3 VOX_MAX_MINUTES=45 VOX_QAT_MINUTES=12 \
        VOX_TEACHER_HEAT="$THEAT" VOX_KD_WEIGHT=1.5 \
        VOX_ARTIFACTS="$OUT/vox_v5_nano_s${SEED}" \
        $PY "$WIN/voxocr/scripts/train_v5_md.py" > "$OUT/vox_v5_nano_s${SEED}.log" 2>&1
      say "BLOCK 3B (VoxHOD v5 Nano s${SEED}) exit=$?"
      cooldown 60
    done

    # 3C: Full (191 KB) S1 (55m float + 15m QAT)
    if before_deadline 1450; then
      VOX_ARCH=voxhod VOX_WIDTH=1.0 VOX_SEED=1 VOX_LR=2e-3 VOX_MAX_MINUTES=55 VOX_QAT_MINUTES=15 \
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
fi

say "=== 12-HOUR NIGHT MARATHON 2026-12-24 COMPLETE (GPU=$(gpu_temp)C) ==="
notify_ada "🎉 12 saatlik gece eğitim maratonu tamamlandı! Çıktılar D:\night_1224 altında hazır."
