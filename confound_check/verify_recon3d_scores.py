"""Recompute the recon3d test tables from the saved per-image scores and compare with the reported tables.

    python confound_check/verify_recon3d_scores.py

Two independent computations per setting: the team's protocol code (r3d.evaluate.summarize, with the same
bootstrap seed) and scikit-learn's roc_auc_score for the point estimates.
"""
import os
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECON = os.path.join(REPO, "3d_reconstruction", "recon3d")
RESULTS = os.path.join(RECON, "results")
sys.path.insert(0, RECON)

from r3d.evaluate import summarize  # noqa: E402
from r3d.split import GENERATORS  # noqa: E402

SETTINGS = ["A", "A_rgb", "B", "R", "S", "D"]


def sklearn_pooled(scores):
    real = scores[scores.source == "real"]
    per = {}
    for g in GENERATORS:
        d = pd.concat([real, scores[scores.source == g]])
        per[g] = roc_auc_score((d.source != "real").astype(int), d.score)
    per["pooled"] = sum(per[g] for g in GENERATORS) / len(GENERATORS)
    return per


def main():
    rows = []
    for s in SETTINGS:
        scores = pd.read_csv(os.path.join(RESULTS, f"r3d_{s}_test_scores.csv"))
        reported = pd.read_csv(os.path.join(RESULTS, f"r3d_{s}_test.csv")).set_index("generator")
        ours = summarize(scores, 1000, 0).set_index("generator")
        sk = sklearn_pooled(scores)
        for g in GENERATORS + ["pooled"]:
            rows.append(dict(
                setting=s, generator=g,
                reported=reported.loc[g, "auroc"], recomputed=ours.loc[g, "auroc"], sklearn=sk[g],
                reported_ci=f"[{reported.loc[g, 'lo']:.3f}, {reported.loc[g, 'hi']:.3f}]",
                recomputed_ci=f"[{ours.loc[g, 'lo']:.3f}, {ours.loc[g, 'hi']:.3f}]",
            ))
        n = scores.source.value_counts()
        print(f"{s}: {len(scores)} test images ({n.get('real', 0)} real)")
    out = pd.DataFrame(rows)
    out["max_abs_diff"] = (out[["recomputed", "sklearn"]].sub(out.reported, axis=0)).abs().max(axis=1)
    pd.set_option("display.width", 200)
    print(out[out.generator == "pooled"].round(4).to_string(index=False))
    print(f"\nlargest difference from a reported value, over all settings and generators: {out.max_abs_diff.max():.2e}")


if __name__ == "__main__":
    main()
