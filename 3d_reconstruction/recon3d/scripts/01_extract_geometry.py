"""Stage 1: MoGe-2 point map, mask and normals plus GeoCalib gravity for every image of the split.

    python scripts/01_extract_geometry.py --data-root DATA --out GEOM            # all 8,652 images, needs a CUDA GPU
    python scripts/01_extract_geometry.py --data-root DATA --out GEOM --limit 4  # smoke test: 4 caption groups per split

Writes GEOM/<image_id>.npz with points (H, W, 3 float32, metres, camera frame), mask (bool), normals (float16),
gravity (3,), plus GEOM/summary.csv. Finished images are skipped, so the run can be resumed.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from _common import load_config

from r3d.common import load_split


def extract(rows, data_root, out_dir, cfg, rec=None):
    """rows: DataFrame slice of the split. Returns one summary dict per processed image."""
    from r3d.reconstruct import Reconstructor
    rec = rec or Reconstructor(cfg)
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for r in rows.itertuples():
        target = os.path.join(out_dir, f"{r.image_id}.npz")
        if os.path.exists(target):
            continue
        o = rec(os.path.join(data_root, r.path))
        np.savez_compressed(target, **o)
        z = o["points"][..., 2][o["mask"]]
        summary.append(dict(image_id=r.image_id, valid_fraction=float(o["mask"].mean()),
                            median_depth=float(np.median(z)) if z.size else float("nan"),
                            gravity_x=float(o["gravity"][0]), gravity_y=float(o["gravity"][1]),
                            gravity_z=float(o["gravity"][2])))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="caption groups per split (0 = all)")
    a = ap.parse_args()
    rows = load_split(a.data_root, a.limit)
    print(f"reading {len(rows)} images from {a.data_root}; writing geometry to {a.out}")
    t0 = time.time()
    summary = extract(rows, a.data_root, a.out, load_config())
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    print(f"{len(summary)} new images in {time.time() - t0:.0f} s")
