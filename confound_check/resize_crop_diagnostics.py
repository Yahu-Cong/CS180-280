"""Does the recon3d score track the resize-ratio or crop confound? Uses only the saved test scores and metadata.

    python confound_check/resize_crop_diagnostics.py

1. Per-generator AUROC against each generator's downsampling factor to 256 px (real photos: about 1.9x after the
   centre crop). If a score mainly tracked the resize ratio, generators resized like the real photos (Midjourney,
   1.7x) would be the hardest to separate and generators resized very differently (DALL-E 3 1.05x, SDXL/SD3 4x)
   the easiest.
2. Within the real test photos only (one source, so no generator identity): rank correlation of the score with the
   photo's downsampling factor and aspect ratio.
"""
import os
import sys

import pandas as pd
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "3d_reconstruction", "recon3d", "results")
sys.path.insert(0, os.path.join(REPO, "3d_reconstruction", "recon3d"))

from r3d.evaluate import per_generator_auroc  # noqa: E402
from r3d.split import GENERATORS  # noqa: E402

SETTINGS = ["A", "A_rgb", "B", "R", "S", "D"]


def load_meta():
    m = pd.read_csv(os.path.join(REPO, "coco_indoor_trainval", "metadata.csv"))
    m = m.rename(columns={"caption_id": "caption_group", "generator": "source"})
    short = m[["orig_width", "orig_height"]].min(axis=1)
    m["downsample"] = short / 256                     # centre crop keeps the short side, then resize to 256
    m["aspect"] = m[["orig_width", "orig_height"]].max(axis=1) / short
    return m[["caption_group", "source", "instance", "downsample", "aspect", "orig_width", "orig_height"]]


def main():
    meta = load_meta()
    factor = meta.groupby("source").downsample.median()
    print("median downsampling factor to 256 px:", factor.round(2).to_dict())

    table = {}
    for s in SETTINGS:
        sc = pd.read_csv(os.path.join(RESULTS, f"r3d_{s}_test_scores.csv"))
        table[s] = per_generator_auroc(sc)
    t = pd.DataFrame(table).T[GENERATORS + ["pooled"]]
    gap = (factor[GENERATORS] / factor["real"]).apply(lambda r: max(r, 1 / r))
    print("\nper-generator test AUROC; last row: how many times more or less than the real photos each generator"
          " is downsampled")
    t.loc["resize gap vs real"] = list(gap.values) + [float("nan")]
    print(t.round(3).to_string())
    for s in SETTINGS:
        rho = spearmanr(gap.values, t.loc[s, GENERATORS].values).statistic
        print(f"  {s}: rank correlation of per-generator AUROC with the resize gap = {rho:+.2f} (5 generators)")

    print("\nwithin the real test photos only:")
    for s in SETTINGS:
        sc = pd.read_csv(os.path.join(RESULTS, f"r3d_{s}_test_scores.csv"))
        real = sc[sc.source == "real"].merge(meta, on=["caption_group", "source", "instance"], how="left")
        assert real.downsample.notna().all()
        r1 = spearmanr(real.score, real.downsample)
        r2 = spearmanr(real.score, real.aspect)
        print(f"  {s}: n={len(real)}  score vs downsampling rho={r1.statistic:+.3f} (p={r1.pvalue:.2f})"
              f"  score vs aspect ratio rho={r2.statistic:+.3f} (p={r2.pvalue:.2f})")
    real = meta[meta.source == "real"]
    print(f"\nreal photos: downsampling factor ranges {real.downsample.min():.2f}-{real.downsample.max():.2f}, "
          f"{(real.aspect == 1).sum()} of {len(real)} natively square")


if __name__ == "__main__":
    main()
