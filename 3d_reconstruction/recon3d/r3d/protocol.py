"""Copy of save_results from baselines/common.py (kept identical so recon3d runs on its own)."""
import os

import numpy as np
import pandas as pd

from .evaluate import operating_point, summarize


def save_results(meta, score, out, name, cfg):
    """Protocol outputs for one method. `score`: higher = more likely generated, one value per row of `meta`.

    Writes <name>_test.csv (per-generator and pooled AUROC with 95% intervals), <name>_operating_point.csv
    (threshold at 5% false positives on val reals, applied to test) and <name>_test_scores.csv.
    """
    os.makedirs(out, exist_ok=True)
    scored = meta.assign(score=np.asarray(score, dtype=float))
    val, test = scored[scored.split == "val"], scored[scored.split == "test"]
    table = summarize(test, cfg["evaluation"]["bootstrap_resamples"], cfg["evaluation"]["seed"])
    table.insert(0, "method", name)
    table.to_csv(os.path.join(out, f"{name}_test.csv"), index=False)
    pd.DataFrame([operating_point(val, test, cfg["evaluation"]["target_fpr"])]).to_csv(
        os.path.join(out, f"{name}_operating_point.csv"), index=False)
    test[["caption_group", "source", "instance", "score"]].to_csv(
        os.path.join(out, f"{name}_test_scores.csv"), index=False)
    print(table.round(3).to_string(index=False))
    return table
