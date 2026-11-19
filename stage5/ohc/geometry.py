"""Homogeneous-geometry helpers for single-view-metrology camera-height
estimation, per object_height_consistency_spec.md Sec 2.

Deviation from the spec (documented in DEVIATIONS.md): Sec 2.3 gives a
"numerically safe" ratio using Euclidean norms, which are always >= 0. Sec
2.2 and the pseudocode (`if ratio <= 0: continue`) require a *signed*
ratio so objects taller than the camera are handled correctly. This module
replaces the norm with a signed scalar projection onto the known vertical
line direction, which reduces to the spec's formula in absolute value and
recovers the same infinity-limit behavior, but preserves sign.
"""
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return None
    return v / n


def to_homogeneous_point(p):
    x, y = p
    return np.array([x, y, 1.0])


def line_through(p_h, q_h):
    """Homogeneous line through two homogeneous points (cross product)."""
    return np.cross(np.asarray(p_h, dtype=float), np.asarray(q_h, dtype=float))


def intersect_lines(l1, l2):
    """Homogeneous intersection point of two homogeneous lines."""
    return np.cross(np.asarray(l1, dtype=float), np.asarray(l2, dtype=float))


def dehomogenize(p_h, eps=1e-9):
    x, y, w = p_h
    if abs(w) < eps:
        return None
    return np.array([x / w, y / w])


def vertical_vp(K, g):
    """v_z = K g (homogeneous). Sec 2.1."""
    return K @ np.asarray(g, dtype=float)


def horizon_line(K, g):
    """l_h = K^-T g (homogeneous line). Sec 2.1."""
    return np.linalg.inv(K).T @ np.asarray(g, dtype=float)


def horizon_point_on_line(b, vz, lh):
    """c = intersection of line(b, v_z) with the horizon l_h. Sec 2.2."""
    line_through_b_vz = line_through(to_homogeneous_point(b), vz)
    c_h = intersect_lines(line_through_b_vz, lh)
    return dehomogenize(c_h)


def _scalar_proj_to_vp(p, vz, direction):
    """Signed scalar proportional to the distance from finite point p to the
    (possibly infinite) homogeneous point vz, measured along `direction`.

    Fixes the sign loss in spec Sec 2.3: that section's formula uses
    ||v_w p - (v_x, v_y)||, an unsigned norm. Taking the dot product with
    the known line direction instead of the norm keeps the sign, while the
    |v_w| scaling still cancels in any ratio of two such projections (same
    algebra as Sec 2.3, since d(A,vz)/d(B,vz) = proj(A)/proj(B) up to a
    common positive factor when direction is a unit vector and A, B, vz are
    collinear with it).
    """
    vx, vy, vw = vz
    return vw * np.dot(p, direction) - np.dot(np.array([vx, vy]), direction)


def camera_height_ratio(b, t, c, vz, direction):
    """ratio = H / h, per Sec 2.2's cross-ratio formula, signed.

    H = h * d(c,b) * d(t,vz) / (d(t,b) * d(c,vz))

    Returns None if the object's own extent (t - b) is degenerate or if the
    ratio works out non-positive (physically invalid placement).
    """
    b, t, c = np.asarray(b, float), np.asarray(t, float), np.asarray(c, float)
    d_tb = np.dot(t - b, direction)
    if abs(d_tb) < 1e-9:
        return None
    d_cb = np.dot(c - b, direction)
    proj_t = _scalar_proj_to_vp(t, vz, direction)
    proj_c = _scalar_proj_to_vp(c, vz, direction)
    if abs(proj_c) < 1e-12:
        return None
    ratio = (d_cb / d_tb) * (proj_t / proj_c)
    if ratio <= 0:
        return None
    return ratio


def log_height_and_variance(prior_logmean, prior_logstd, ratio, b, t, c,
                             direction, sigma_px, sigma_hz):
    """Sec 2.4: log H_i and its first-order variance."""
    b, t, c = np.asarray(b, float), np.asarray(t, float), np.asarray(c, float)
    d_cb = abs(np.dot(c - b, direction))
    d_tb = abs(np.dot(t - b, direction))
    log_h = prior_logmean + float(np.log(ratio))
    var = (
        prior_logstd ** 2
        + sigma_px ** 2 * (1.0 / d_cb ** 2 + 1.0 / d_tb ** 2)
        + sigma_hz ** 2 / d_cb ** 2
    )
    return log_h, var
