"""Make a training set with a chosen share of empty tiles from a mine_negatives.py output.

mine_negatives.py appends the added empty tiles (hard and random negatives) after the
original training tiles. This keeps every original tile and a random subset of the added
ones, so that the share of empty tiles is the target. Other splits are linked, not copied.

    python subsample_negatives.py <base_train.npz> <hn_dir> <out_dir> <empty_share, e.g. 0.45>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    base, hn, out, share = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
    original = len(np.load(base)["counts"])
    data = np.load(hn / "train.npz")
    counts, n_added = data["counts"], len(data["counts"]) - original
    empty_orig, total_orig = int((counts[:original] == 0).sum()), original
    # (empty_orig + k) / (total_orig + k) = share  ->  k = (share * total - empty) / (1 - share)
    k = int(round((share * total_orig - empty_orig) / (1 - share)))
    k = max(0, min(k, n_added))
    pick = np.sort(np.random.default_rng(3).choice(n_added, k, replace=False)) + original
    keep = np.concatenate([np.arange(original), pick])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "train.npz", images=data["images"][keep], boxes=data["boxes"], counts=counts[keep])
    for split in ("val", "test", "wisard"):
        link = out / f"{split}.npz"
        if not link.exists():
            os.symlink(os.path.realpath(hn / f"{split}.npz"), link)
    print(f"{len(keep)} tiles, {int((counts[keep] == 0).sum())} empty "
          f"({(counts[keep] == 0).mean():.1%}), {k} of {n_added} added negatives kept")


if __name__ == "__main__":
    main()
