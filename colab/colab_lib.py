"""Helpers for colab/recon3d_probe_dav2.ipynb: probing the recon3d setting-A classifier, and a Depth Anything V2
point-cloud variant of setting A.

Reuses recon3d's own code (r3d.*) for gravity alignment, the valid-point cloud, mean||max pooling, the
logistic-regression head and the protocol metrics, so every number is comparable with
result/yahu_recon3d_result.md. Only `Models` needs a GPU; everything else is NumPy.
"""
import os
import time

import numpy as np
import pandas as pd

from r3d.cloud import gravity_rotation, pool_mean_max, rotate, valid_cloud
from r3d.evaluate import auroc
from r3d.heads import head_scores

H = W = 256
CATEGORIES = ["floor", "raised horizontal", "ceiling", "vertical", "slanted/curved"]


# ---------------------------------------------------------------- geometry

def backproject(Z, K):
    """(H, W) metric depth and pinhole K -> (H, W, 3) points, OpenCV camera frame (x right, y down, z forward)."""
    h, w = Z.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    return np.stack([(u - K[0, 2]) / K[0, 0] * Z, (v - K[1, 2]) / K[1, 1] * Z, Z], axis=-1).astype(np.float32)


def normals_from_points(P, valid):
    """Normals of an (H, W, 3) point map from the cross product of forward differences, facing the camera.

    Same construction as depth_normal/dn/geometry.depth_to_normals. Returns normals and a validity mask (the last
    row and column have no forward difference)."""
    du = np.zeros_like(P)
    dv = np.zeros_like(P)
    du[:, :-1] = P[:, 1:] - P[:, :-1]
    dv[:-1] = P[1:] - P[:-1]
    n = -np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    ok = valid & np.isfinite(n).all(-1)
    ok[-1], ok[:, -1] = False, False
    return n.astype(np.float32), ok


def normal_convention(moge_normals, moge_points, mask):
    """Per-axis signs that map normals_from_points output onto MoGe-2's normal convention.

    Returns (signs (3,), M) where M[i, j] is the mean product of MoGe-2 axis i and point-derived axis j over valid
    pixels. A clean match has |diag| large and off-diagonals small."""
    n_pts, ok = normals_from_points(moge_points, mask)
    a = moge_normals[ok].astype(np.float64)
    b = n_pts[ok].astype(np.float64)
    M = a.T @ b / len(a)
    return np.sign(np.diag(M)), M


def region_labels(coord, normal, up_sign=1.0):
    """Label each gravity-aligned point (z up) by surface orientation and height.

    floor: up-facing and within 15 cm of the lowest 2% of heights; ceiling: down-facing and within 15 cm of the
    highest 2%; raised horizontal: other up-facing surfaces (tables, counters, beds); vertical: walls and the
    fronts of furniture; slanted/curved: everything else. Purely geometric, no object detector."""
    h = coord[:, 2]
    nz = normal[:, 2] * up_sign
    lo, hi = np.percentile(h, [2, 98])
    lab = np.full(len(coord), "slanted/curved", dtype=object)
    lab[np.abs(nz) < 0.3] = "vertical"
    up, down = nz > 0.8, nz < -0.8
    lab[up] = "raised horizontal"
    lab[up & (h < lo + 0.15)] = "floor"
    lab[down & (h > hi - 0.15)] = "ceiling"
    lab[down & ~(h > hi - 0.15)] = "slanted/curved"
    return lab


def depth_edges(points, mask, rel=0.05):
    """Pixels on a depth discontinuity (an occlusion boundary): distance to the camera jumps by more than `rel`
    (relative) to a 4-neighbour."""
    r = np.linalg.norm(points, axis=-1)
    edge = np.zeros(mask.shape, bool)
    for a, b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                 ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        both = mask[a] & mask[b]
        jump = both & (np.abs(r[a] - r[b]) > rel * np.minimum(r[a], r[b]))
        edge[a] |= jump
        edge[b] |= jump
    return edge


# ---------------------------------------------------------------- attribution

def attribution(feat, head):
    """Exact split of (score - intercept) over the points, for recon3d's head on the l2-normalised mean||max
    embedding.

    score - b = c . e / |e|, e = [mean_i f_i, max_i f_i]. The mean half gives point i the share c_mean . f_i / (N |e|);
    the max half of channel j goes to the point(s) that attain the maximum (ties, e.g. points in the same 2 cm
    grid cell, share it equally). The per-point values sum to the score minus the intercept.
    Returns (per-point attribution (N,), embedding (2D,))."""
    feat = np.asarray(feat, dtype=np.float32)
    n, d = feat.shape
    mx = feat.max(0)
    e = np.concatenate([feat.mean(0), mx])
    norm = max(float(np.linalg.norm(e)), 1e-12)
    c = np.asarray(head["coef"], dtype=np.float64)
    mean_part = feat.astype(np.float64) @ c[:d] / (n * norm)
    is_max = feat == mx
    share = c[d:] * mx / (is_max.sum(0) * norm)
    max_part = is_max.astype(np.float64) @ share
    return mean_part + max_part, e


def pixel_map(values, idx, shape=(H, W)):
    out = np.full(shape, np.nan)
    out[idx[:, 0], idx[:, 1]] = values
    return out


def block_sum(pmap, cell=16):
    """Sum a per-pixel map over cell x cell blocks (NaN counts as 0); returns an (H/cell, W/cell) array."""
    h, w = pmap.shape
    return np.nan_to_num(pmap).reshape(h // cell, cell, w // cell, cell).sum((1, 3))


def category_attribution(attr, labels, edges_pt):
    """Per category: number of points and summed attribution; edges / non-edges as two extra rows."""
    rows = []
    for c in CATEGORIES:
        k = labels == c
        rows.append(dict(category=c, n=int(k.sum()), attr_sum=float(attr[k].sum())))
    for name, k in (("depth edge", edges_pt), ("not an edge", ~edges_pt)):
        rows.append(dict(category=name, n=int(k.sum()), attr_sum=float(attr[k].sum())))
    return rows


def summarize_attribution(long_df):
    """Average over images, per class (generated / real) and category: share of points and attribution per point.

    `long_df`: one row per (image, category) with columns image_id, source, category, n, n_total, attr_sum."""
    d = long_df.copy()
    d["cls"] = np.where(d.source == "real", "real", "generated")
    d["share"] = d.n / d.n_total
    d["per_point_x1e4"] = np.where(d.n >= 100, d.attr_sum / d.n.clip(lower=1) * 1e4, np.nan)
    g = d.groupby(["category", "cls"]).agg(share=("share", "mean"), per_point_x1e4=("per_point_x1e4", "mean"),
                                           images=("per_point_x1e4", "count")).unstack("cls")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g["per_point_gap"] = g.per_point_x1e4_generated - g.per_point_x1e4_real
    order = CATEGORIES + ["depth edge", "not an edge"]
    return g.reindex([c for c in order if c in g.index])


# ---------------------------------------------------------------- evaluation helpers

def auroc_with_ci(neg, pos, n_boot=1000, seed=0):
    """AUROC of pos (label 1) vs neg (label 0), with a 95% interval resampling caption groups.

    neg, pos: DataFrames with caption_group and score."""
    d = pd.concat([neg.assign(y=0), pos.assign(y=1)], ignore_index=True)
    point = auroc(d.y.values, d.score.values)
    groups = [g for _, g in d.groupby("caption_group")]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        draws.append(auroc(s.y.values, s.score.values))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def save_chunk(folder, name, ids, X):
    np.savez(os.path.join(folder, f"{name}.npz"), ids=np.asarray(ids), X=np.asarray(X, np.float32))


def load_chunks(folder, prefix):
    files = sorted(f for f in os.listdir(folder) if f.startswith(prefix + "_") and f.endswith(".npz"))
    ids, X = [], []
    for f in files:
        z = np.load(os.path.join(folder, f), allow_pickle=True)
        ids.extend(z["ids"].tolist())
        X.append(z["X"])
    return ids, (np.concatenate(X) if X else np.zeros((0, 0), np.float32))


class Timer:
    def __init__(self, total, label):
        self.total, self.label, self.t0, self.done = total, label, time.time(), 0

    def step(self, k=1, every=100):
        self.done += k
        if self.done % every == 0 or self.done == self.total:
            el = time.time() - self.t0
            eta = el / self.done * (self.total - self.done)
            print(f"{self.label}: {self.done}/{self.total}  {el / 60:.1f} min elapsed, about {eta / 60:.1f} min left",
                  flush=True)


# ---------------------------------------------------------------- models (GPU)

class Models:
    """MoGe-2 + GeoCalib (recon3d's Reconstructor), the frozen Concerto encoder, and optionally Depth Anything V2."""

    def __init__(self, cfg, dav2=True):
        import point_transformer_v3 as ptv3
        import torch
        from r3d.reconstruct import Reconstructor

        self.torch, self.cfg = torch, cfg
        self.seed = cfg["models"]["seed"]
        self.max_dist = cfg["encoder"]["max_dist_m"]
        self.min_points = cfg["encoder"]["min_points"]
        self.grid = cfg["encoder"]["grid_size"]
        self.rec = Reconstructor(cfg)
        self.enc = ptv3.load("concerto")                      # as r3d.encode.Encoder("concerto")
        self.dav2_sign = np.ones(3, np.float32)
        if dav2:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"   # as depth_normal/config.yaml
            self.dproc = AutoImageProcessor.from_pretrained(name)
            self.dnet = AutoModelForDepthEstimation.from_pretrained(name).cuda().eval()

    # -- clouds: dict(coord, normal) gravity-aligned z-up, idx (row, col) of each point, points (H, W, 3) camera
    #    frame, mask (H, W) of the points kept

    def moge_cloud(self, path):
        o = self.rec(path)
        coord, idx = valid_cloud(o["points"], o["mask"], self.max_dist)
        R = gravity_rotation(-o["gravity"])                  # as recon3d scripts/02_embed.cloud_inputs
        normals = o["normals"].astype(np.float32)
        geo_n, _ = normals_from_points(o["points"], o["mask"])   # for region labels only: OpenCV frame, faces camera
        return dict(coord=rotate(coord, R).astype(np.float32),
                    normal=rotate(normals[idx[:, 0], idx[:, 1]], R).astype(np.float32),
                    label_normal=rotate(geo_n[idx[:, 0], idx[:, 1]], R).astype(np.float32),
                    idx=idx, points=o["points"], mask=o["mask"], raw_normals=normals)

    def dav2_cloud(self, path):
        from PIL import Image
        torch = self.torch
        torch.manual_seed(self.seed)
        img = Image.open(path).convert("RGB")
        w, h = img.size
        with torch.no_grad():                                 # as depth_normal/dn/estimators.py
            x = self.dproc(images=img, return_tensors="pt").to("cuda")
            d = self.dnet(**x).predicted_depth[None]
            Z = torch.nn.functional.interpolate(d, size=(h, w), mode="bilinear",
                                                align_corners=False)[0, 0].float().cpu().numpy()
            geo = self.rec.geocalib
            cal = geo.calibrate(geo.load_image(path).cuda())
        f, c = cal["camera"].f[0].cpu().numpy(), cal["camera"].c[0].cpu().numpy()
        K = np.array([[f[0], 0, c[0]], [0, f[1], c[1]], [0, 0, 1]], dtype=np.float32)
        g = cal["gravity"].vec3d[0].float().cpu().numpy()
        P = backproject(Z, K)
        N, ok = normals_from_points(P, Z > 0.1)
        N = N * self.dav2_sign
        coord, idx = valid_cloud(P, ok, self.max_dist)
        R = gravity_rotation(-g)
        return dict(coord=rotate(coord, R).astype(np.float32),
                    normal=rotate(N[idx[:, 0], idx[:, 1]], R).astype(np.float32),
                    idx=idx, points=P, mask=ok)

    def features(self, coord, normal):
        """Per-point Concerto features (N, 1232), geometry only (colour zeros), as recon3d setting A."""
        torch = self.torch
        torch.manual_seed(self.seed)
        color = np.zeros((len(coord), 3), np.float32)
        with torch.no_grad():
            f = self.enc.embed(coord.astype(np.float32), color, normal.astype(np.float32), grid_size=self.grid)
        return f.float().cpu().numpy()

    def embedding(self, cloud, keep=None):
        """Setting-A embedding (2464,) of a cloud, optionally of a subset of its points; zeros if too few points."""
        coord, normal = cloud["coord"], cloud["normal"]
        if keep is not None:
            coord, normal = coord[keep], normal[keep]
        if len(coord) < self.min_points:
            return np.zeros(2 * self.cfg["encoder"]["feature_dim"], np.float32)
        return pool_mean_max(self.features(coord, normal))

    def score(self, cloud, head, keep=None):
        return float(head_scores(self.embedding(cloud, keep)[None], head)[0])
