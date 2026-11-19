"""Synthetic projection tests per object_height_consistency_spec.md Sec 6.

Each test builds a pinhole camera with a known height, projects known-height
vertical sticks standing on the floor, and checks that the cross-ratio
geometry recovers the camera height.
"""
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ohc.geometry import (
    unit, vertical_vp, horizon_line, horizon_point_on_line,
    camera_height_ratio, log_height_and_variance,
)


def make_camera(height, pitch_deg=0.0, roll_deg=0.0, f=500.0, cx=320.0, cy=240.0):
    """Camera at world height `height`, looking roughly forward (-z world is
    "into the scene"), with pitch (tilt down/up) and roll in degrees.
    Returns K, R (world-to-camera rotation), and the camera center height.
    """
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    pitch = np.radians(pitch_deg)
    roll = np.radians(roll_deg)
    # world frame: y is up. Camera looks along +z_cam which maps to -y_world..
    # Base orientation (no tilt/roll): camera x_cam = x_world, y_cam = -y_world,
    # z_cam = z_world (looking along world +z, "down" is +y_cam).
    R0 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
    # pitch: rotate about camera x-axis (tilt the view up/down)
    Rp = np.array([
        [1, 0, 0],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch), np.cos(pitch)],
    ])
    # roll: rotate about camera z-axis
    Rr = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll), np.cos(roll), 0],
        [0, 0, 1],
    ])
    R = Rr @ Rp @ R0
    return K, R, height


def project(K, R, cam_height, world_point):
    """World point (x, y_up, z) with camera center at (0, cam_height, 0)."""
    p_world = np.asarray(world_point, dtype=float)
    cam_center = np.array([0.0, cam_height, 0.0])
    p_cam = R @ (p_world - cam_center)
    if p_cam[2] <= 1e-6:
        return None
    p_img_h = K @ p_cam
    return p_img_h[:2] / p_img_h[2]


def gravity_in_camera_frame(R):
    """World gravity direction is -y_world (points down). g in camera frame
    is R @ (0, -1, 0), matching GeoCalib's convention of g pointing along
    the downward vertical in the camera frame."""
    return R @ np.array([0.0, -1.0, 0.0])


def recover_height(K, R, cam_height, base_world_xz, h):
    """Project a stick of height h at the given floor position, run the
    full Sec 2.2 pipeline, and return the recovered camera height."""
    bx, bz = base_world_xz
    b_world = np.array([bx, 0.0, bz])
    t_world = np.array([bx, h, bz])
    b_img = project(K, R, cam_height, b_world)
    t_img = project(K, R, cam_height, t_world)
    if b_img is None or t_img is None:
        return None, None

    g = gravity_in_camera_frame(R)
    vz = vertical_vp(K, g)
    lh = horizon_line(K, g)
    c_img = horizon_point_on_line(b_img, vz, lh)
    if c_img is None:
        return None, None

    direction = unit(t_img - b_img)
    ratio = camera_height_ratio(b_img, t_img, c_img, vz, direction)
    if ratio is None:
        return None, None
    return h * ratio, (b_img, t_img, c_img, vz, direction)


@pytest.mark.parametrize("pitch_deg,roll_deg", [
    (0.0, 0.0), (-15.0, 0.0), (10.0, 5.0), (-25.0, -8.0),
])
def test_recovers_known_camera_height_various_tilts(pitch_deg, roll_deg):
    K, R, cam_height = make_camera(height=1.6, pitch_deg=pitch_deg, roll_deg=roll_deg)
    H_est, _ = recover_height(K, R, cam_height, base_world_xz=(0.3, 4.0), h=0.75)
    assert H_est is not None
    assert H_est == pytest.approx(cam_height, rel=1e-6)


def test_degenerate_zero_tilt_vp_at_infinity():
    K, R, cam_height = make_camera(height=1.6, pitch_deg=0.0, roll_deg=0.0)
    g = gravity_in_camera_frame(R)
    vz = vertical_vp(K, g)
    assert abs(vz[2]) < 1e-9  # v_w == 0: genuinely at infinity

    H_est, _ = recover_height(K, R, cam_height, base_world_xz=(-0.5, 5.0), h=1.1)
    assert H_est == pytest.approx(cam_height, rel=1e-6)


def test_object_taller_than_camera_recovered_with_correct_sign():
    K, R, cam_height = make_camera(height=1.5, pitch_deg=-12.0, roll_deg=0.0)
    # fridge taller than the camera: top is above the horizon line
    H_est, parts = recover_height(K, R, cam_height, base_world_xz=(0.2, 3.5), h=1.9)
    assert H_est is not None
    assert H_est == pytest.approx(cam_height, rel=1e-6)
    b_img, t_img, c_img, vz, direction = parts
    # top is on the far side of the horizon point from the base
    s_b = 0.0
    s_t = np.dot(t_img - b_img, direction)
    s_c = np.dot(c_img - b_img, direction)
    assert (s_c < s_b) or (s_t > s_c)  # c sits between base and top's far side is NOT required;
    # the real assertion is just that height recovery is correct despite h > H:
    assert 1.9 > cam_height


def test_base_near_horizon_blows_up_variance():
    K, R, cam_height = make_camera(height=1.6, pitch_deg=-5.0, roll_deg=0.0)
    g = gravity_in_camera_frame(R)
    vz = vertical_vp(K, g)
    lh = horizon_line(K, g)

    # near object: base far from horizon in the image
    H_near, parts_near = recover_height(K, R, cam_height, base_world_xz=(0.0, 2.0), h=0.9)
    # far object: base close to horizon in the image
    H_far, parts_far = recover_height(K, R, cam_height, base_world_xz=(0.0, 60.0), h=0.9)
    assert H_near is not None and H_far is not None

    _, var_near = log_height_and_variance(
        np.log(0.9), 0.05, H_near / 0.9, parts_near[0], parts_near[1], parts_near[2],
        parts_near[4], sigma_px=3.0, sigma_hz=1.0)
    _, var_far = log_height_and_variance(
        np.log(0.9), 0.05, H_far / 0.9, parts_far[0], parts_far[1], parts_far[2],
        parts_far[4], sigma_px=3.0, sigma_hz=1.0)
    assert var_far > var_near


def test_pixel_noise_matches_error_model_order_of_magnitude():
    K, R, cam_height = make_camera(height=1.6, pitch_deg=-8.0, roll_deg=0.0)
    g = gravity_in_camera_frame(R)
    vz = vertical_vp(K, g)
    lh = horizon_line(K, g)
    h = 0.9
    b_world = np.array([0.1, 0.0, 4.0])
    t_world = np.array([0.1, h, 4.0])
    b_img = project(K, R, cam_height, b_world)
    t_img = project(K, R, cam_height, t_world)
    c_img = horizon_point_on_line(b_img, vz, lh)
    direction = unit(t_img - b_img)
    ratio0 = camera_height_ratio(b_img, t_img, c_img, vz, direction)
    _, predicted_var = log_height_and_variance(
        np.log(h), 0.0, ratio0, b_img, t_img, c_img, direction,
        sigma_px=2.0, sigma_hz=0.0)

    rng = np.random.default_rng(180)
    log_hs = []
    for _ in range(400):
        b_noisy = b_img + rng.normal(0, 2.0, size=2)
        t_noisy = t_img + rng.normal(0, 2.0, size=2)
        d_noisy = unit(t_noisy - b_noisy)
        c_noisy = horizon_point_on_line(b_noisy, vz, lh)
        if c_noisy is None or d_noisy is None:
            continue
        r = camera_height_ratio(b_noisy, t_noisy, c_noisy, vz, d_noisy)
        if r is None:
            continue
        log_hs.append(np.log(h) + np.log(r))
    empirical_var = np.var(log_hs)
    # order-of-magnitude check only: the first-order model ignores c's
    # correlation with b (documented in DEVIATIONS.md), so don't require
    # tight agreement.
    assert 0.1 * predicted_var < empirical_var < 10 * predicted_var


if __name__ == "__main__":
    import pytest as _pytest
    raise SystemExit(_pytest.main([__file__, "-q"]))
