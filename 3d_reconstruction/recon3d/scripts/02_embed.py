"""Stage 2: one embedding per image for one experiment setting, saved as <setting>_embed.npy (rows in split order).

    python scripts/02_embed.py --setting A --data-root DATA --geom GEOM --out EMB [--limit 4]

Settings (Recon3D_ResearchPlan_v2.md, section 4.1):
    A      Concerto, geometry only (coordinates + MoGe-2 normals; colour passed as zeros)
    A_rgb  Concerto, with the image colours
    B      Sonata, geometry only
    R      Concerto architecture with random (untrained) weights, geometry only
    D      DINOv2 ViT-L/14 on the RGB image (control, no 3D)
    S      six depth statistics of the point map (control, no encoder)
Points farther than encoder.max_dist_m from the camera are dropped; coordinates are rotated so that gravity points
along -z (r3d.cloud.gravity_rotation) before encoding.
"""
import argparse
import os
import time

import numpy as np
from _common import load_config

from r3d.cloud import depth_statistics, gravity_rotation, rotate, valid_cloud
from r3d.common import load_split, save_embedding

ENCODERS = {"A": ("concerto", False, None), "A_rgb": ("concerto", True, None),
            "B": ("sonata", False, None), "R": ("concerto", False, "random")}


def load_geometry(geom_dir, image_id):
    z = np.load(os.path.join(geom_dir, f"{image_id}.npz"))
    return z["points"], z["mask"], z["normals"].astype(np.float32), z["gravity"]


def cloud_inputs(geom_dir, data_root, row, with_color, max_dist=None):
    """Gravity-aligned coord (N, 3), normal (N, 3) and optional colour (N, 3) of the valid pixels of one image."""
    points, mask, normals, g = load_geometry(geom_dir, row.image_id)
    coord, idx = valid_cloud(points, mask, max_dist)
    R = gravity_rotation(-g)       # GeoCalib's vec3d points UP in the y-down camera frame (checked on floor normals)
    coord = rotate(coord, R).astype(np.float32)
    normal = rotate(normals[idx[:, 0], idx[:, 1]], R).astype(np.float32)
    color = None
    if with_color:
        from PIL import Image
        img = np.asarray(Image.open(os.path.join(data_root, row.path)).convert("RGB"))
        color = img[idx[:, 0], idx[:, 1]].astype(np.float32)
    return coord, normal, color


def embed(setting, meta, data_root, geom_dir, cfg):
    if setting == "D":
        from PIL import Image

        from r3d.dino import dino_features
        imgs = np.stack([np.asarray(Image.open(os.path.join(data_root, p)).convert("RGB")) for p in meta.path])
        return dino_features(imgs, cfg["models"]["dino"])
    if setting == "S":
        return np.stack([depth_statistics(*load_geometry(geom_dir, i)[:2], max_dist=cfg["encoder"]["max_dist_m"]) for i in meta.image_id])
    import torch
    from r3d.encode import Encoder
    preset, with_color, random = ENCODERS[setting]
    enc = Encoder(preset, cfg["encoder"]["grid_size"],
                  random_seed=cfg["encoder"]["random_weights_seed"] if random else None)
    rows, empty = [], []
    zero = np.zeros(2 * cfg["encoder"]["feature_dim"], np.float32)
    for r in meta.itertuples():
        torch.manual_seed(cfg["models"]["seed"])
        coord, normal, color = cloud_inputs(geom_dir, data_root, r, with_color, cfg["encoder"]["max_dist_m"])
        if len(coord) < cfg["encoder"]["min_points"]:       # MoGe-2's metric scale failed: no evidence
            empty.append(r.image_id)
            rows.append(zero)
        else:
            rows.append(enc(coord, normal, color))
    embed.empty = empty
    return np.stack(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", required=True, choices=["A", "A_rgb", "B", "R", "D", "S"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--geom", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    meta = load_split(a.data_root, a.limit)
    t0 = time.time()
    X = embed(a.setting, meta, a.data_root, a.geom, cfg)
    save_embedding(meta, X, a.out, a.setting)
    print(f"{a.setting}: embedding {X.shape} in {time.time() - t0:.0f} s -> {a.out}")
