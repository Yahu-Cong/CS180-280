"""Synthetic checks of r3d.cloud. Run:  python tests/test_cloud.py   (or: python -m pytest tests)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r3d.cloud import DOWN, depth_statistics, gravity_rotation, pool_mean_max, rotate, valid_cloud


def test_gravity_maps_to_minus_z():
    rng = np.random.default_rng(0)
    for g in list(rng.normal(size=(20, 3))) + [[0, 1, 0], [0, 0, -1], [0, 0, 1], [1, 0, 0], [0, -1, 0]]:
        R = gravity_rotation(g)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(R @ (np.asarray(g) / np.linalg.norm(g)), DOWN, atol=1e-9), g


def test_level_camera_is_a_pure_axis_swap():
    """Camera frame (y down, z forward): gravity (0, 1, 0). A floor point below the camera ends up at z < 0."""
    R = gravity_rotation([0, 1, 0])
    floor = rotate(np.array([[0.0, 1.5, 3.0]]), R)[0]       # 1.5 m below, 3 m ahead
    assert floor[2] < -1.4
    assert np.isclose(np.linalg.norm(floor), np.linalg.norm([0, 1.5, 3.0]))   # rotation keeps lengths


def test_vertical_normal_stays_vertical():
    g = np.array([0.1, 0.9, 0.3])                            # a tilted camera
    R = gravity_rotation(g)
    up_camera = -g / np.linalg.norm(g)
    assert np.allclose(rotate(up_camera, R), [0, 0, 1], atol=1e-9)


def test_zero_gravity_rejected():
    try:
        gravity_rotation([0, 0, 0])
    except ValueError:
        return
    raise AssertionError("zero gravity vector must be rejected")


def test_valid_cloud_and_depth_statistics():
    h = w = 8
    pts = np.zeros((h, w, 3), np.float32)
    pts[..., 2] = np.linspace(1, 5, h * w).reshape(h, w)
    mask = np.ones((h, w), bool)
    mask[0] = False
    pts[1, 1] = np.nan
    cloud, idx = valid_cloud(pts, mask)
    assert cloud.shape == (h * w - w - 1, 3) and idx.shape == (cloud.shape[0], 2)
    stats = depth_statistics(pts, mask)
    assert stats.shape == (6,) and np.isclose(stats[4], cloud.shape[0] / (h * w))
    assert np.isclose(stats[3], stats[2] - stats[1])


def test_far_points_are_dropped_consistently():
    h = w = 4
    pts = np.ones((h, w, 3), np.float32)
    pts[0, 0] = [0.0, 0.0, 1500.0]                          # an outlier 1.5 km away
    mask = np.ones((h, w), bool)
    cloud, idx = valid_cloud(pts, mask, max_dist=20.0)
    assert cloud.shape[0] == h * w - 1 and np.abs(cloud).max() < 20
    assert depth_statistics(pts, mask, max_dist=20.0)[4] == (h * w - 1) / (h * w)
    assert valid_cloud(pts, mask)[0].shape[0] == h * w      # no cap: unchanged behaviour


def test_pooling_shape():
    feat = np.arange(12, dtype=np.float32).reshape(4, 3)
    v = pool_mean_max(feat)
    assert v.shape == (6,) and np.allclose(v[:3], feat.mean(0)) and np.allclose(v[3:], feat.max(0))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
