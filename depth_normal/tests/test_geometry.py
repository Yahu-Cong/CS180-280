"""Synthetic checks of dn.geometry. Run:  python -m pytest tests   (or: python tests/test_geometry.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dn.geometry import depth_to_normals, disagreement


def tilted_plane(h=64, w=64, f=60.0, tilt_deg=30.0):
    """Depth of a plane through (0, 0, 3) whose normal is tilted about the y axis; and its true normal."""
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float32)
    t = np.deg2rad(tilt_deg)
    n = np.array([np.sin(t), 0.0, -np.cos(t)])          # faces the camera (z < 0)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u, dtype=float)], -1)
    Z = (n @ np.array([0, 0, 3.0])) / (rays @ n)         # solve n.(Z * ray) = n.(0, 0, 3)
    return Z.astype(np.float64), K, n


def test_plane_normal_recovered():
    Z, K, n = tilted_plane()
    N_D, valid = depth_to_normals(Z, K)
    assert valid[:-1, :-1].all() and not valid[-1].any() and not valid[:, -1].any()
    E = disagreement(N_D, np.broadcast_to(n, N_D.shape))
    assert E[valid].max() < 1e-4


def test_wrong_normal_gives_expected_E():
    Z, K, n = tilted_plane()
    N_D, valid = depth_to_normals(Z, K)
    t = np.deg2rad(40.0)                                  # predicted normal 40 degrees away from the truth
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    E = disagreement(N_D, np.broadcast_to(R @ n, N_D.shape))
    assert abs(E[valid].mean() - (1 - np.cos(t))) < 1e-3


def test_range():
    a = np.array([[[0, 0, -1.0]]])
    assert disagreement(a, a)[0, 0] == 0 and disagreement(a, -a)[0, 0] == 2


if __name__ == "__main__":
    test_plane_normal_recovered(); test_wrong_normal_gives_expected_E(); test_range()
    print("geometry tests passed")
