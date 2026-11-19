"""Camera calibration: GeoCalib wrapper + a self-contained LSD/RANSAC
vertical-VP cross-check, per object_height_consistency_spec.md Sec 2.1/3.

Deviation from the spec (DEVIATIONS.md): Sec 6's reuse table claims both
of these are free, cached from "Method 1" and "the VP work". Neither
exists in this repo (confirmed: no stage1/stage2/stage3, no GeoCalib or VP
code anywhere but here). Both are built fresh below.
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# GeoCalib
# ---------------------------------------------------------------------------

def _best_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_geocalib_model(weights="pinhole", device=None):
    from geocalib import GeoCalib
    model = GeoCalib(weights=weights)
    model.eval()
    model = model.to(device or _best_device())
    return model


def calibrate_image(model, image_path):
    """Returns dict: K (3x3 np.ndarray), g (3,) unit gravity in camera
    frame, gravity_uncertainty (float, radians, from GeoCalib directly)."""
    device = next(model.parameters()).device
    img = model.load_image(image_path).to(device)
    out = model.calibrate(img)
    K = out["camera"].K[0].detach().cpu().numpy()
    g = out["gravity"].vec3d[0].detach().cpu().numpy()
    gravity_uncertainty = float(out["gravity_uncertainty"][0].detach().cpu().numpy())
    return {"K": K, "g": g, "gravity_uncertainty_rad": gravity_uncertainty}


# ---------------------------------------------------------------------------
# LSD line detection (self-contained; see collinearity work in stage4 for
# the same approach, not imported across branches)
# ---------------------------------------------------------------------------

def detect_line_segments(gray, min_length_frac=0.02):
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw = detector.detect(gray)[0]
    if raw is None:
        return []
    diagonal = float(np.hypot(*gray.shape[:2]))
    min_length = min_length_frac * diagonal
    segments = []
    for line in raw.reshape(-1, 4):
        x1, y1, x2, y2 = line
        if np.hypot(x2 - x1, y2 - y1) >= min_length:
            segments.append((np.array([x1, y1]), np.array([x2, y2])))
    return segments


# ---------------------------------------------------------------------------
# RANSAC vertical vanishing point from near-vertical line segments
# ---------------------------------------------------------------------------

def _segment_angle_from_vertical_deg(p1, p2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    angle = np.degrees(np.arctan2(abs(dx), abs(dy)))  # 0 = vertical, 90 = horizontal
    return angle


def _homogeneous_line(p1, p2):
    a = np.array([p1[0], p1[1], 1.0])
    b = np.array([p2[0], p2[1], 1.0])
    return np.cross(a, b)


def estimate_vertical_vp_ransac(segments, angle_tolerance_deg=40.0,
                                 ransac_iters=300, inlier_thresh=0.02,
                                 min_candidates=2, seed=180):
    """Returns (vz_homogeneous, inlier_count, candidate_lines) or None.

    vz is normalized so that (vx, vy, vw) has unit norm; sign is arbitrary
    (ratio computations elsewhere are sign-invariant under a global scale
    of vz, see geometry.py's camera_height_ratio).
    """
    candidates = [
        (p1, p2) for p1, p2 in segments
        if _segment_angle_from_vertical_deg(p1, p2) <= angle_tolerance_deg
    ]
    if len(candidates) < min_candidates:
        return None

    lines = [_homogeneous_line(p1, p2) for p1, p2 in candidates]
    lines = [l / (np.linalg.norm(l[:2]) + 1e-12) for l in lines]  # normalize (a,b) to unit

    rng = np.random.default_rng(seed)
    n = len(lines)
    best_inliers = []
    best_count = -1
    for _ in range(min(ransac_iters, n * (n - 1) // 2 if n > 1 else 1)):
        i, j = rng.choice(n, size=2, replace=False)
        hyp = np.cross(lines[i], lines[j])
        if np.linalg.norm(hyp) < 1e-9:
            continue
        hyp = hyp / np.linalg.norm(hyp)
        residuals = np.array([abs(np.dot(l, hyp)) for l in lines])
        inliers = np.where(residuals < inlier_thresh)[0]
        if len(inliers) > best_count:
            best_count = len(inliers)
            best_inliers = inliers

    if best_count < min_candidates:
        return None

    # refine: smallest right-singular-vector of the inlier lines
    L = np.stack([lines[k] for k in best_inliers])
    _, _, Vt = np.linalg.svd(L)
    vz = Vt[-1]
    vz = vz / np.linalg.norm(vz)
    return vz, int(best_count), [candidates[k] for k in best_inliers]


def vp_direction_for_comparison(vz, image_center):
    """Canonical direction (unit 2-vector) from the image center toward vz,
    for comparing a finite-or-infinite VP against another one. Works for
    vz at infinity (direction given directly by (vx, vy))."""
    vx, vy, vw = vz
    if abs(vw) < 1e-6:
        d = np.array([vx, vy])
    else:
        d = np.array([vx / vw, vy / vw]) - np.asarray(image_center, dtype=float)
    n = np.linalg.norm(d)
    if n < 1e-12:
        return None
    d = d / n
    # canonicalize sign: point "upward" in image coords (negative y)
    if d[1] > 0:
        d = -d
    return d


def vp_cross_check_angle_deg(vz_geocalib, vz_lsd, image_center):
    d1 = vp_direction_for_comparison(vz_geocalib, image_center)
    d2 = vp_direction_for_comparison(vz_lsd, image_center)
    if d1 is None or d2 is None:
        return None
    cos_angle = np.clip(np.dot(d1, d2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))
