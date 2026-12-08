"""Step 2: raw averaged disagreement (no training).

    python scripts/02_score_baselines.py --data-root DATA --maps MAPS --out results

Two scores per image over all valid pixels (no edge mask): the mean of E, and the mean of the pixels whose E
is above the image's median. Higher E means
"more likely generated"; nothing is fitted or chosen, so both are simply evaluated on TEST (per-generator and
pooled AUROC, 95% bootstrap over caption groups). Writes results/scores_all.csv (per-image scores for every split)
and results/baseline_test.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd
from _common import load_config

from dn.data import load_split
from dn.evaluate import summarize
from dn.scores import raw_scores


def main(data_root, maps, out, cfg, limit=0):
    os.makedirs(out, exist_ok=True)
    meta = load_split(data_root, limit)
    rows = []
    for r in meta.itertuples():
        z = np.load(os.path.join(maps, f"{r.image_id}.npz"))
        rows.append(raw_scores(z["E"].astype(np.float32), z["valid"]))
    scores = pd.concat([meta, pd.DataFrame(rows)], axis=1)
    scores.to_csv(os.path.join(out, "scores_all.csv"), index=False)

    test = scores[scores.split == "test"]
    tables = []
    for stat in ("mean", "mean_above_median"):
        t = summarize(test.assign(score=test[stat]), cfg["evaluation"]["bootstrap_resamples"],
                      cfg["evaluation"]["seed"])
        t.insert(0, "statistic", stat)
        tables.append(t)
    table = pd.concat(tables)
    table.to_csv(os.path.join(out, "baseline_test.csv"), index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(a.data_root, a.maps, a.out, load_config(), a.limit)
