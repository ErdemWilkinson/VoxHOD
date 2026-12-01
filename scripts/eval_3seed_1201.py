"""Evaluate 3-seed FN_HSD (74.7 KB) & FV_HSD (191 KB) on unseen HERIDAL test, WiSARD, NOMAD 4k."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_sweep import THRESHOLDS, heatmaps, metrics, peak_lists, per_tile_counts  # noqa: E402

WIN = Path(os.environ.get("VOX_REPO", Path(__file__).resolve().parent.parent))
DATA = Path(os.environ.get("VOX_DATA", "/mnt/d/datasets/voxhod"))
CACHE = Path(os.environ.get("VOX_CACHE", "/mnt/d/vox_1124"))
OUT = WIN / "artifacts_night_1201"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "FN_HSD_3seed": [
        ("FN_HSD", WIN / "artifacts_FN_HSD_1124/voxhod_qat_int8.tflite"),
        ("FN_HSD_S2", WIN / "artifacts_FN_HSD_S2_1201/voxhod_qat_int8.tflite"),
        ("FN_HSD_S3", WIN / "artifacts_FN_HSD_S3_1201/voxhod_qat_int8.tflite"),
    ],
    "FV_HSD_3seed": [
        ("FV_HSD", WIN / "artifacts_FV_HSD_1124/voxhod_qat_int8.tflite"),
        ("FV_HSD_S2", WIN / "artifacts_FV_HSD_S2_1201/voxhod_qat_int8.tflite"),
        ("FV_HSD_S3", WIN / "artifacts_FV_HSD_S3_1201/voxhod_qat_int8.tflite"),
    ],
}


def idx_at_recall(m: dict, target: float) -> int:
    ok = np.flatnonzero(m["recall"] >= target)
    return int(ok[-1]) if len(ok) else 0


def idx_at_fa(m: dict, max_fa: float) -> int:
    ok = np.flatnonzero(m["fa_per_tile"] <= max_fa)
    return int(ok[0]) if len(ok) else len(THRESHOLDS) - 1


def main() -> None:
    ds = {s: np.load(DATA / f"{s}.npz") for s in ("test", "wisard", "nomad_tn")}
    k20 = list(THRESHOLDS).index(0.20)
    summary = {}

    for gname, models in GROUPS.items():
        print(f"\n=== {gname} ===")
        seed_rows = []
        for key, path in models:
            cur = {}
            for s in ("test", "wisard", "nomad_tn"):
                cf = CACHE / f"{key}_{s}.npy"
                if not cf.exists():
                    np.save(cf, heatmaps(path, ds[s]["images"]))
                hm = np.load(cf)
                cur[s] = metrics(*per_tile_counts(peak_lists(hm), ds[s]["boxes"], ds[s]["counts"]))
            mt, mw, mn = cur["test"], cur["wisard"], cur["nomad_tn"]
            j80 = idx_at_recall(mt, 0.80)
            j03 = idx_at_fa(mt, 0.30)
            jw05 = idx_at_fa(mw, 0.50)
            row = {
                "key": key,
                "size_kb": round(path.stat().st_size / 1024.0, 1),
                "fa_at_80rec": float(mt["fa_per_tile"][j80]),
                "prec_at_80rec": float(mt["precision"][j80]),
                "nomad4k_at_80rec": float(mn["fa_per_tile"][j80]),
                "rec_at_03fa": float(mt["recall"][j03]),
                "small_rec_at_03fa": float(mt["small_recall"][j03]),
                "wisard_rec_at_05fa": float(mw["recall"][jw05]),
                "t020_rec": float(mt["recall"][k20]),
                "t020_fa": float(mt["fa_per_tile"][k20]),
            }
            seed_rows.append(row)
            print(f"  {key:10s} ({row['size_kb']:5.1f}K) | @80%Rec FA={row['fa_at_80rec']:.3f} Prec={row['prec_at_80rec']*100:4.1f}% NOMAD={row['nomad4k_at_80rec']:.2f} | @0.3FA Rec={row['rec_at_03fa']*100:5.1f}% (Sm {row['small_rec_at_03fa']*100:4.1f}%) | WiSARD@0.5FA={row['wisard_rec_at_05fa']*100:5.1f}%")

        agg = {}
        for metric in ("fa_at_80rec", "prec_at_80rec", "nomad4k_at_80rec", "rec_at_03fa", "small_rec_at_03fa", "wisard_rec_at_05fa"):
            vals = np.array([r[metric] for r in seed_rows])
            agg[metric] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)), "min": float(vals.min()), "max": float(vals.max())}
        summary[gname] = {"seeds": seed_rows, "aggregate": agg}
        print(f"  MEAN±STD   | @80%Rec FA={agg['fa_at_80rec']['mean']:.3f}±{agg['fa_at_80rec']['std']:.3f} NOMAD={agg['nomad4k_at_80rec']['mean']:.2f}±{agg['nomad4k_at_80rec']['std']:.2f} | @0.3FA Rec={agg['rec_at_03fa']['mean']*100:.1f}±{agg['rec_at_03fa']['std']*100:.1f}% | WiSARD@0.5FA={agg['wisard_rec_at_05fa']['mean']*100:.1f}±{agg['wisard_rec_at_05fa']['std']*100:.1f}%")

    (OUT / "voxhod_3seed_ci_1201.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
