"""CPU tests for colab_lib (no GPU, no torch):  python colab/test_colab_lib.py"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "3d_reconstruction", "recon3d"))
sys.path.insert(0, HERE)

import colab_lib as L  # noqa: E402
from r3d.cloud import pool_mean_max  # noqa: E402
from r3d.heads import head_scores  # noqa: E402

HEAD = os.path.join(os.path.dirname(HERE), "3d_reconstruction", "recon3d", "results", "r3d_A_head.npz")


def test_attribution_sums_to_score():
    head = dict(np.load(HEAD))
    rng = np.random.default_rng(0)
    base = rng.normal(size=(3000, 1232)).astype(np.float32)
    feat = np.repeat(base, 3, axis=0)                     # duplicated rows = points sharing a grid cell (ties)
    attr, e = L.attribution(feat, head)
    assert np.allclose(e, pool_mean_max(feat))
    score = head_scores(e[None], head)[0]
    assert abs(attr.sum() + float(head["intercept"]) - score) < 1e-6, (attr.sum(), score)
    assert np.allclose(attr[0::3], attr[1::3])            # tied points share credit equally


def test_backproject_and_normals_plane():
    K = np.array([[200, 0, 128], [0, 200, 128], [0, 0, 1]], np.float32)
    P = L.backproject(np.full((256, 256), 3.0, np.float32), K)   # wall facing the camera at z = 3 m
    n, ok = L.normals_from_points(P, np.ones((256, 256), bool))
    assert np.allclose(n[ok], [0, 0, -1], atol=1e-5)               # faces the camera
    assert not ok[-1].any() and not ok[:, -1].any()


def test_normal_convention_recovers_flips():
    K = np.array([[200, 0, 128], [0, 200, 128], [0, 0, 1]], np.float32)
    v = np.arange(256)[:, None].repeat(256, 1)
    Z = 2.0 + 0.004 * v + 0.002 * np.arange(256)[None]             # tilted plane: all three axes vary
    P = L.backproject(Z.astype(np.float32), K)
    n, ok = L.normals_from_points(P, np.ones((256, 256), bool))
    flip = np.array([1, -1, -1], np.float32)
    signs, M = L.normal_convention(n * flip, P, ok)
    assert np.array_equal(signs, flip), (signs, M)


def test_region_labels_room():
    rng = np.random.default_rng(0)
    floor = np.c_[rng.uniform(0, 4, (500, 2)), np.zeros(500)]
    ceil = np.c_[rng.uniform(0, 4, (500, 2)), np.full(500, 2.5)]
    wall = np.c_[np.full(500, 4.0), rng.uniform(0, 4, 500), rng.uniform(0, 2.5, 500)]
    table = np.c_[rng.uniform(1, 2, (200, 2)), np.full(200, 0.75)]
    coord = np.vstack([floor, ceil, wall, table])
    normal = np.vstack([np.tile([0, 0, 1], (500, 1)), np.tile([0, 0, -1], (500, 1)),
                        np.tile([-1, 0, 0], (500, 1)), np.tile([0, 0, 1], (200, 1))]).astype(float)
    lab = L.region_labels(coord, normal)
    assert (lab[:500] == "floor").all() and (lab[500:1000] == "ceiling").all()
    assert (lab[1000:1500] == "vertical").all() and (lab[1500:] == "raised horizontal").all()


def test_depth_edges():
    P = L.backproject(np.where(np.arange(256)[None] < 128, 2.0, 4.0).repeat(256, 0).astype(np.float32),
                      np.array([[200, 0, 128], [0, 200, 128], [0, 0, 1]], np.float32))
    e = L.depth_edges(P, np.ones((256, 256), bool))
    assert e[:, 127].all() and e[:, 128].all() and e.sum() == 2 * 256


def test_auroc_ci_and_blocks():
    neg = pd.DataFrame(dict(caption_group=[f"g{i}" for i in range(50)], score=np.arange(50.0)))
    pos = pd.DataFrame(dict(caption_group=[f"g{i}" for i in range(50)], score=np.arange(50.0) + 100))
    a, lo, hi = L.auroc_with_ci(neg, pos, n_boot=50)
    assert a == 1.0 and lo == 1.0
    m = np.full((256, 256), np.nan)
    m[:16, :16] = 1.0
    b = L.block_sum(m)
    assert b.shape == (16, 16) and b[0, 0] == 256 and b.sum() == 256


def test_summarize_attribution():
    rows = []
    for img, src, val in (("a", "real", -1.0), ("b", "sd21", 2.0)):
        for c in L.CATEGORIES + ["depth edge", "not an edge"]:
            rows.append(dict(image_id=img, source=src, category=c, n=200, n_total=1000, attr_sum=val * 200))
    s = L.summarize_attribution(pd.DataFrame(rows))
    assert np.allclose(s.per_point_gap, 3e4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
