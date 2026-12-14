"""Geometry: from a depth map and camera intrinsics to the depth-implied surface normal and the disagreement E.

Camera convention everywhere: x right, y down, z forward (into the scene). Normals face the camera
(their z component is negative). Pure numpy, no GPU needed.
"""
import numpy as np


def depth_to_normals(Z, K, min_depth=0.1):
    """Surface normals implied by a depth map.

    Z: (H, W) metric depth in metres.  K: (3, 3) pinhole intrinsics.
    Returns N_D (H, W, 3) unit normals and valid (H, W) bool.
    Each pixel is back-projected to a 3D point P = Z * K^-1 [u, v, 1]; the normal is the cross product of the
    forward differences of P along u and v, flipped to face the camera. The last row and column have no
    forward difference and are marked invalid, as are pixels with depth <= min_depth.
    """
    h, w = Z.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.stack([(u - cx) / fx * Z, (v - cy) / fy * Z, Z], axis=-1)
    dP_du = np.zeros_like(P)
    dP_dv = np.zeros_like(P)
    dP_du[:, :-1] = P[:, 1:] - P[:, :-1]
    dP_dv[:-1] = P[1:] - P[:-1]
    n = -np.cross(dP_du, dP_dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    valid = np.isfinite(n).all(-1) & (Z > min_depth)
    valid[-1], valid[:, -1] = False, False
    return n, valid


def disagreement(N_D, N_P):
    """E = 1 - N_D . N_P, per pixel, in [0, 2]: 0 = same direction, 1 = perpendicular, 2 = opposite."""
    return 1.0 - np.clip((N_D * N_P).sum(-1), -1.0, 1.0)


def marigold_to_camera(N_raw, signs=(1, -1, -1)):
    """Normalise Marigold's prediction and convert its axes to the camera convention above."""
    n = N_raw / (np.linalg.norm(N_raw, axis=-1, keepdims=True) + 1e-12)
    return n * np.asarray(signs, dtype=np.float32)
