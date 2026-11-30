#!/bin/bash
set -e
WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1123"
PY="/opt/tfgpu/bin/python"
cp "$WIN/voxocr/scripts/threshold_sweep.py" "$WIN/voxocr/scripts/arms_hier.py" /root/vox/scripts/
sed -i 's/\r$//' /root/vox/scripts/threshold_sweep.py /root/vox/scripts/arms_hier.py
export CUDA_VISIBLE_DEVICES="" VOX_THREADS=4 VOX_DATA=/mnt/d/datasets/voxhod_g
VOX_SPLITS=val,test,wisard,nomad_tn_test "$PY" /root/vox/scripts/threshold_sweep.py /mnt/d/vox_g \
  K1L="$WIN/voxocr/artifacts_K1L_1111/voxhod_qat_int8.tflite" \
  H1="$WIN/voxocr/artifacts_H1_1123/voxhod_qat_int8.tflite" \
  H2="$WIN/voxocr/artifacts_H2_1123/voxhod_qat_int8.tflite" \
  H3="$WIN/voxocr/artifacts_H3_1123/voxhod_qat_int8.tflite" \
  HSD="$WIN/voxocr/artifacts_HSD_1123/voxhod_qat_int8.tflite" \
  HSOUP="$WIN/voxocr/artifacts_HSOUP_1123/voxhod_qat_int8.tflite" > "$OUT/sweep_full_1123.txt" 2>&1

ARMS_PAIRED=1 "$PY" /root/vox/scripts/arms_hier.py /mnt/d/vox_g /mnt/d/datasets/voxhod_g /mnt/d/vox_w/groups.npz K1L \
  K=K1L,K2L,K3L H=H1,H2,H3 "$OUT/arms_H_vs_K.json" > "$OUT/arms_H_vs_K.txt" 2>&1

"$PY" /root/vox/scripts/arms_hier.py /mnt/d/vox_g /mnt/d/datasets/voxhod_g /mnt/d/vox_w/groups.npz K1L \
  K=K1L,K2L,K3L SINGLE=HSD,HSOUP "$OUT/arms_single_vs_K.json" > "$OUT/arms_single_vs_K.txt" 2>&1

echo "EVAL_1123_DONE"
