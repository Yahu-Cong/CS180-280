"""Shared helpers for the baselines: find the depth_normal library, load images, evaluate and save results."""
import os
import sys

import numpy as np
import pandas as pd
import yaml
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "depth_normal"), "/root/depth_normal"):   # local checkout or Modal image
    if os.path.isdir(os.path.join(cand, "dn")):
        sys.path.insert(0, cand)
        break

from dn.data import load_split          # noqa: E402  (split reader, shared with the depth-normal code)
from dn.evaluate import auroc, operating_point, summarize   # noqa: E402


def load_config():
    with open(os.path.join(HERE, "config.yaml")) as f:
        return yaml.safe_load(f)


def load_images(meta, data_root):
    """All images of `meta` as one uint8 array (N, H, W, 3)."""
    return np.stack([np.asarray(Image.open(os.path.join(data_root, p)).convert("RGB")) for p in meta.path])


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
