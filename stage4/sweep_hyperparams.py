"""Hyperparameter sweep for SPEC_COLLINEARITY.md Sec 4, run once before protocol
freeze. Measures LSD's own detection noise on synthetic perfectly-collinear
segments (so thresholds are picked to clear the detector's noise floor, not
tuned against any real-data result) and the false-accept rate on synthetic
unrelated segment pairs at candidate thresholds.
"""
import numpy as np
import cv2

from collinearity_geometry import detect_lines, find_collinear_pairs, pair_residual

RNG = np.random.default_rng(180)
CANVAS = 400
DIAGONAL = float(np.hypot(CANVAS, CANVAS))


def draw_segment(img, p1, p2, thickness=2):
    cv2.line(img, (int(round(p1[0])), int(round(p1[1]))),
              (int(round(p2[0])), int(round(p2[1]))), 255, thickness)


def render_collinear_pair(angle_deg, gap_px, seg_len=100):
    img = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    cx, cy = CANVAS / 2, CANVAS / 2
    theta = np.radians(angle_deg)
    direction = np.array([np.cos(theta), np.sin(theta)])
    start = np.array([cx, cy]) - direction * (seg_len + gap_px / 2)
    mid_near_1 = start + direction * seg_len
    mid_near_2 = mid_near_1 + direction * gap_px
    end = mid_near_2 + direction * seg_len
    draw_segment(img, start, mid_near_1)
    draw_segment(img, mid_near_2, end)
    return img


def render_unrelated_pair():
    img = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    for _ in range(2):
        p1 = RNG.uniform(20, CANVAS - 20, size=2)
        angle = RNG.uniform(0, 2 * np.pi)
        p2 = p1 + 80 * np.array([np.cos(angle), np.sin(angle)])
        draw_segment(img, p1, p2)
    return img


def best_pair_residual(img):
    segments = detect_lines(img)
    if len(segments) < 2:
        return None
    pairs = find_collinear_pairs(segments, angle_thresh_deg=90.0, perp_thresh_frac=1.0,
                                  min_gap_frac=0.0, max_gap_frac=1.0, image_diagonal=DIAGONAL)
    if not pairs:
        return None
    residuals = [pair_residual(segments[i], segments[j]) for i, j in pairs]
    return min(residuals, key=lambda r: r["angle_residual_deg"])


def noise_floor():
    angle_errors, offset_errors = [], []
    for angle_deg in (0, 15, 30, 45, 60, 75, 90):
        for _ in range(30):
            gap_px = RNG.uniform(0.015, 0.275) * DIAGONAL
            img = render_collinear_pair(angle_deg, gap_px)
            r = best_pair_residual(img)
            if r is None:
                continue
            angle_errors.append(r["angle_residual_deg"])
            offset_errors.append(r["offset_residual_px"] / DIAGONAL)
    return np.array(angle_errors), np.array(offset_errors)


def false_accept_rate(angle_thresh_deg, perp_thresh_frac, trials=300):
    accepted = 0
    for _ in range(trials):
        img = render_unrelated_pair()
        segments = detect_lines(img)
        pairs = find_collinear_pairs(segments, angle_thresh_deg=angle_thresh_deg,
                                      perp_thresh_frac=perp_thresh_frac,
                                      min_gap_frac=0.015, max_gap_frac=0.275,
                                      image_diagonal=DIAGONAL)
        if pairs:
            accepted += 1
    return accepted / trials


if __name__ == "__main__":
    angle_errors, offset_errors = noise_floor()
    print(f"collinear-pair detector noise floor (n={len(angle_errors)}):")
    print(f"  angle_residual_deg   median={np.median(angle_errors):.3f}  p95={np.percentile(angle_errors, 95):.3f}")
    print(f"  offset_residual_frac median={np.median(offset_errors):.5f}  p95={np.percentile(offset_errors, 95):.5f}")

    print()
    for angle_thresh_deg, perp_thresh_frac in [(1.5, 0.005), (3.0, 0.0075), (5.0, 0.01)]:
        far = false_accept_rate(angle_thresh_deg, perp_thresh_frac)
        print(f"angle_thresh_deg={angle_thresh_deg}, perp_thresh_frac={perp_thresh_frac}: "
              f"false-accept rate on unrelated pairs = {far:.3f}")
