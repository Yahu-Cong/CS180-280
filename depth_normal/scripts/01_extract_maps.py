"""Step 1: compute the 3D maps (depth, N_D, N_P, E) for every image of the split.

    python scripts/01_extract_maps.py --data-root DATA --out MAPS            # all 8,652 images, needs a CUDA GPU
    python scripts/01_extract_maps.py --data-root DATA --out MAPS --limit 4  # smoke test: 4 caption groups per split

DATA is the split folder (contains train/, val/, test/ and metadata.csv). Writes MAPS/<image_id>.npz with
depth (float16), Nd, Np, E (float16), valid (bool), K, plus MAPS/summary.csv (one row per image).
E is computed in float32 before it is stored. Finished images are skipped, so the run can be resumed.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from _common import load_config

from dn.data import load_split
from dn.geometry import depth_to_normals, disagreement


def extract(rows, data_root, out_dir, cfg, est=None):
    """rows: DataFrame slice of the split. Returns one summary dict per processed image."""
    from dn.estimators import Estimators
    est = est or Estimators(cfg)
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for r in rows.itertuples():
        target = os.path.join(out_dir, f"{r.image_id}.npz")
        if os.path.exists(target):
            continue
        Z, K, N_P = est(os.path.join(data_root, r.path))
        N_D, valid = depth_to_normals(Z, K, cfg["geometry"]["min_depth_m"])
        E = disagreement(N_D, N_P)
        np.savez_compressed(target, depth=Z.astype(np.float16), Nd=N_D.astype(np.float16),
                            Np=N_P.astype(np.float16), E=E.astype(np.float16), valid=valid, K=K)
        e = E[valid]
        summary.append(dict(image_id=r.image_id, fx=float(K[0, 0]), fy=float(K[1, 1]),
                            depth_median=float(np.median(Z)), frac_valid=float(valid.mean()),
                            E_mean=float(e.mean()), E_median=float(np.median(e))))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="caption groups per split (0 = all)")
    a = ap.parse_args()
    cfg = load_config()
    rows = load_split(a.data_root, a.limit)
    print(f"reading {len(rows)} images from {a.data_root}; writing maps to {a.out}")
    t0 = time.time()
    summary = extract(rows, a.data_root, a.out, cfg)
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    print(f"{len(summary)} new images in {time.time() - t0:.0f} s")
