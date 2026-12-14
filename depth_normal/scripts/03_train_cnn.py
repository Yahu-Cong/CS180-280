"""Step 3: train the small CNN on the 3D maps, in three input versions; val picks the epoch, test is used once.

    python scripts/03_train_cnn.py --data-root DATA --maps MAPS --out results     # needs a CUDA GPU
    python scripts/03_train_cnn.py ... --inputs e                                 # one version only

Input versions (see dn/cnn.py): e (1 channel), diff = N_D - N_P (3 channels), both = N_D and N_P (6 channels).
For every version writes results/cnn_<input>_test.csv (per-generator and pooled AUROC, 95% intervals from 1,000
caption-group bootstraps), results/cnn_<input>_operating_point.csv (threshold at 5% false positives on val reals,
applied to test) and results/cnn_<input>_test_scores.csv (caption_group, source, instance, score per test image).
Memory: the stored maps (7 channels) are held in RAM as float16, about 8 GB for the full split.
"""
import argparse
import os

import numpy as np
import pandas as pd
from _common import load_config

from dn.cnn import INPUTS, load_maps, make_input, predict, train
from dn.data import load_split
from dn.evaluate import auroc, operating_point, summarize


def main(data_root, maps, out, cfg, limit=0, inputs=INPUTS):
    os.makedirs(out, exist_ok=True)
    meta = load_split(data_root, limit)
    print(f"loading maps for {len(meta)} images ...")
    stored = np.stack([load_maps(maps, i) for i in meta.image_id])
    y, fold = meta.label.values, meta.split.values

    for kind in inputs:
        print(f"\n=== input version: {kind} ===")
        X = make_input(stored, kind)
        net, best_val = train(X, y, fold, cfg, auroc)
        print(f"best validation AUROC {best_val:.3f}; evaluating on test once")

        scored = meta.assign(score=0.0)
        for split in ("val", "test"):
            idx = np.where(fold == split)[0]
            scored.loc[idx, "score"] = predict(net, X, idx)
        val, test = scored[scored.split == "val"], scored[scored.split == "test"]

        table = summarize(test, cfg["evaluation"]["bootstrap_resamples"], cfg["evaluation"]["seed"])
        table.insert(0, "input", kind)
        table["best_val_auroc"] = best_val
        table.to_csv(os.path.join(out, f"cnn_{kind}_test.csv"), index=False)
        pd.DataFrame([operating_point(val, test, cfg["evaluation"]["target_fpr"])]).to_csv(
            os.path.join(out, f"cnn_{kind}_operating_point.csv"), index=False)
        test[["caption_group", "source", "instance", "score"]].to_csv(
            os.path.join(out, f"cnn_{kind}_test_scores.csv"), index=False)
        print(table.round(3).to_string(index=False))
        del X


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS), choices=INPUTS)
    a = ap.parse_args()
    main(a.data_root, a.maps, a.out, load_config(), a.limit, a.inputs)
