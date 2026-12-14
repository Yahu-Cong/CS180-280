"""Fit the logistic-regression head on every saved embedding and write the protocol tables.

    python scripts/03_fit_eval.py --data-root DATA --emb EMB --out results [--limit 4] [--settings A B D]

Train fits, val chooses C, test is scored once. Output names are r3d_<setting> (r3d_A_test.csv, ...) plus
r3d_<setting>_head.npz, the trained logistic-regression weights.
--shuffle-check also fits on permuted train labels and prints the val / test AUROC (should be near 0.5).
"""
import argparse
import os

import numpy as np
from _common import load_config

from r3d.common import auroc, load_embedding, load_split
from r3d.heads import fit_head
from r3d.protocol import save_results

ALL = ["A", "A_rgb", "B", "R", "D", "S"]


def main(data_root, emb, out, cfg, limit=0, settings=None, shuffle_check=False):
    meta = load_split(data_root, limit)
    for s in settings or ALL:
        if not os.path.exists(os.path.join(emb, f"{s}_embed.npy")):
            print(f"skip {s}: no embedding in {emb}")
            continue
        X = load_embedding(meta, emb, s)
        norm = "standard" if s == "S" else "l2"
        print(f"== {s}  {X.shape}")
        score, head = fit_head(X, meta, cfg["heads"]["C_grid"], norm)
        save_results(meta, score, out, f"r3d_{s}", cfg)
        np.savez(os.path.join(out, f"r3d_{s}_head.npz"), **head)        # the trained classifier (tiny)
        if shuffle_check:
            rng = np.random.default_rng(0)
            m2 = meta.copy()
            tr = (m2.split == "train").values
            m2.loc[tr, "label"] = rng.permutation(m2.loc[tr, "label"].values)
            sc, _ = fit_head(X, m2, cfg["heads"]["C_grid"], norm, verbose=False)
            for part in ("val", "test"):
                k = (meta.split == part).values
                print(f"  shuffled-label {part} AUROC {auroc(meta.label.values[k], sc[k]):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--settings", nargs="*", default=None)
    ap.add_argument("--shuffle-check", action="store_true")
    a = ap.parse_args()
    main(a.data_root, a.emb, a.out, load_config(), a.limit, a.settings, a.shuffle_check)
