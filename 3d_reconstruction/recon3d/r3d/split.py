"""Copy of depth_normal/dn/data.py (kept identical so recon3d runs on its own, without the other folders)."""
import os

import pandas as pd

SOURCES = ["real", "sd21", "sdxl", "sd3", "dalle3", "midjourney"]
GENERATORS = SOURCES[1:]


def load_split(data_root, limit=0, splits=None):
    """Return a DataFrame with one row per image: split, caption_group, source, instance, path, image_id, label.

    label is 0 for real photographs and 1 for generated images. `limit` keeps the first N caption groups
    of every split (smoke tests); `splits` restricts to e.g. ["val"].
    """
    meta = pd.read_csv(os.path.join(data_root, "metadata.csv"))
    meta["image_id"] = meta.caption_group + "_" + meta.source + "_" + meta.instance.astype(str)
    meta["label"] = (meta.source != "real").astype(int)
    if splits:
        meta = meta[meta.split.isin(splits)]
    if limit:
        keep = meta.groupby("split").caption_group.transform(lambda s: s.isin(sorted(s.unique())[:limit]))
        meta = meta[keep]
    return meta.reset_index(drop=True)
