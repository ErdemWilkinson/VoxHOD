#!/bin/bash
# Wait for FV_HSD QAT to finish and copy, then stop night_1124.sh (skipping FV_SOUP) and run Stage 3 eval!
set -u
WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1124"
TARGET="$WIN/voxocr/artifacts_FV_HSD_1124/voxhod_qat_int8.tflite"
PY="/opt/tfgpu/bin/python"

echo "CUTOFF WATCHER: waiting for $TARGET ($(date '+%F %T'))" | tee -a "$OUT/status.txt"
while [ ! -s "$TARGET" ]; do
  sleep 10
done
sleep 5
echo "CUTOFF WATCHER: FV_HSD QAT saved! Stopping night_1124.sh to skip FV_SOUP ($(date '+%F %T'))" | tee -a "$OUT/status.txt"
pkill -f "/root/vox/jobs/night_1124.sh" 2>/dev/null || true
pkill -f "python.*train.py" 2>/dev/null || true
sleep 3

echo "STAGE 3 START (cutoff mode): Full unseen benchmark ($(date '+%F %T'))" | tee -a "$OUT/status.txt"
export CUDA_VISIBLE_DEVICES="" VOX_THREADS=4 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
"$PY" /root/vox/scripts/eval_1124.py > "$OUT/benchmark_1124.txt" 2>&1
echo "STAGE 3 EVAL exit=$? ($(date '+%F %T'))" | tee -a "$OUT/status.txt"
echo "CUTOFF FINISH ALL DONE!" | tee -a "$OUT/status.txt"
