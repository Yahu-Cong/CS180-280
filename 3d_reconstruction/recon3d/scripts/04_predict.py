"""Score images from a saved embedding with a saved classifier (no GPU, no scikit-learn needed).

    python scripts/04_predict.py --embed A_embed.npy --ids A_ids.csv --head results/r3d_A_head.npz \\
        [--check results/r3d_A_test_scores.csv]

Prints the first scores. With --check, compares the scores of the test images with the saved test-score file and
reports the largest difference (it should be about 1e-9: the head reproduces the published numbers).
"""
import argparse

import numpy as np
import pandas as pd
from _common import ROOT  # noqa: F401  (puts recon3d/ on sys.path)

from r3d.heads import head_scores

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--check", default=None, help="r3d_<setting>_test_scores.csv to compare with")
    a = ap.parse_args()
    head = dict(np.load(a.head))
    X = np.load(a.embed)
    ids = pd.read_csv(a.ids).image_id.values
    score = head_scores(X, head)
    out = pd.DataFrame({"image_id": ids, "score": score})
    print(out.head().to_string(index=False))
    if a.check:
        ref = pd.read_csv(a.check)
        ref["image_id"] = ref.caption_group + "_" + ref.source + "_" + ref.instance.astype(str)
        m = ref.merge(out, on="image_id", suffixes=("_saved", "_here"))
        print(f"{len(m)} test images compared; max |difference| = {np.abs(m.score_saved - m.score_here).max():.2e}")
