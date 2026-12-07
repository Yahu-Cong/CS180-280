"""Shared helpers: load the config, read and write embeddings; re-exports the split reader and evaluation functions."""
import os

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                    # recon3d/

from .evaluate import auroc, operating_point, summarize   # noqa: E402,F401
from .split import load_split                               # noqa: E402,F401


def load_config():
    with open(os.path.join(ROOT, "config.yaml")) as f:
        return yaml.safe_load(f)


def save_embedding(meta, X, folder, name):
    """Rows of X follow the order of `meta`; ids.csv records that order so it can be checked on load."""
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, f"{name}_embed.npy"), np.asarray(X, dtype=np.float32))
    meta[["image_id"]].to_csv(os.path.join(folder, f"{name}_ids.csv"), index=False)


def load_embedding(meta, folder, name):
    X = np.load(os.path.join(folder, f"{name}_embed.npy"))
    ids = pd.read_csv(os.path.join(folder, f"{name}_ids.csv")).image_id.values
    if len(ids) != len(meta) or (ids != meta.image_id.values).any():
        raise ValueError(f"{name}: embedding rows do not match the split rows")
    return X
