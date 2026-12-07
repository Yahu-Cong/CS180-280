"""Point-cloud helpers: gravity alignment, the cloud of valid pixels, depth statistics, pooling. NumPy only.

Camera convention (MoGe-2, OpenCV): x right, y down, z forward. The 3D encoders were pretrained on z-up room
scans, so each cloud is rotated so that gravity points along -z.
"""
import numpy as np

DOWN = np.array([0.0, 0.0, -1.0])


def gravity_rotation(g):
    """Rotation R with R @ g_unit = (0, 0, -1): the smallest rotation that makes z point up.

    `g` is the direction of gravity ("down") in the camera frame. The rotation around the vertical axis (yaw)
    is the smallest one consistent with this, i.e. it is not chosen by us.
    """
    g = np.asarray(g, dtype=np.float64)
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("gravity vector must be finite and non-zero")
    g = g / norm
    v = np.cross(g, DOWN)
    c = float(g @ DOWN)
    s = np.linalg.norm(v)
    if s < 1e-8:                                   # already aligned, or exactly opposite
        if c > 0:
            return np.eye(3)
        axis = np.array([1.0, 0.0, 0.0]) if abs(g[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = axis - (axis @ g) * g
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)   # 180 degree rotation about an axis perpendicular to g
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)       # Rodrigues, with sin = s and cos = c


def rotate(x, R):
    """Apply R to an array of 3-vectors (..., 3)."""
    return np.asarray(x, dtype=np.float64) @ R.T


def valid_mask(points, mask, max_dist=None):
    """Valid pixels: in the mask, finite, and (if max_dist is set) within max_dist metres of the camera.

    MoGe-2 occasionally puts points far away (windows, sky): 39 of the 8,652 images have points beyond 100 m and
    two beyond 1,000 m, which does not fit the encoder's grid. The same cap is applied to every image.
    """
    ok = mask & np.isfinite(points).all(-1)
    if max_dist is not None:
        ok &= np.linalg.norm(np.where(ok[..., None], points, 0.0), axis=-1) <= max_dist
    return ok


def valid_cloud(points, mask, max_dist=None):
    """(N, 3) coordinates of the valid pixels of an (H, W, 3) point map, and their (row, col) indices."""
    ok = valid_mask(points, mask, max_dist)
    idx = np.argwhere(ok)
    return points[ok].astype(np.float32), idx


def depth_statistics(points, mask, max_dist=None):
    """The six scale / framing numbers of experiment S (all in metres except the fraction), over the same
    valid pixels as the encoder input."""
    ok = valid_mask(points, mask, max_dist)
    z = points[..., 2][ok]
    if z.size == 0:                                    # nothing inside the cap: only the fraction is defined
        out = np.full(6, np.nan)
        out[4] = 0.0
        return out
    p10, p90 = np.percentile(z, [10, 90])
    pts = points[ok]
    spread = float(np.linalg.norm(pts - pts.mean(0), axis=1).mean())
    return np.array([np.median(z), p10, p90, p90 - p10, ok.mean(), spread], dtype=np.float64)


DEPTH_STAT_NAMES = ["median_depth", "p10_depth", "p90_depth", "depth_spread", "valid_fraction", "mean_dist_to_centroid"]


def pool_mean_max(feat):
    """(N, D) per-point features -> one (2 * D,) vector: mean over points joined with max over points."""
    feat = np.asarray(feat, dtype=np.float32)
    return np.concatenate([feat.mean(0), feat.max(0)])
