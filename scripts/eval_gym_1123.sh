#!/bin/bash
set -e
WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
OUT="$WIN/voxocr/artifacts_night_1123"
PY="/opt/tfgpu/bin/python"
GRP="/mnt/d/vox_w/groups.npz"
export CUDA_VISIBLE_DEVICES=""

ARMS_PAIRED=1 "$PY" /root/vox/scripts/arms_hier.py /mnt/d/vox_g /mnt/d/datasets/voxhod_g "$GRP" K1L \
  K=K1L,K2L,K3L HSD=HSD,HSD2,HSD3 "$OUT/arms_HSD3_vs_K3.json" > "$OUT/arms_HSD3_vs_K3.txt" 2>&1

"$PY" /root/vox/scripts/arms_hier.py /mnt/d/vox_g /mnt/d/datasets/voxhod_g "$GRP" K1L \
  H=H1,H2,H3 HSD=HSD,HSD2,HSD3 "$OUT/arms_HSD3_vs_H3.json" > "$OUT/arms_HSD3_vs_H3.txt" 2>&1

"$PY" /root/vox/scripts/arms_hier.py /mnt/d/vox_g /mnt/d/datasets/voxhod_g "$GRP" K1L \
  PUB=PUB_NANO,PUB_V3 HSD=HSD,HSD2,HSD3 "$OUT/arms_HSD3_vs_PUB.json" > "$OUT/arms_HSD3_vs_PUB.txt" 2>&1

echo "ARMS_GYM_OK"
