import numpy as np
import cv2
import pytest

from collinearity_geometry import detect_lines, find_collinear_pairs, pair_residual, score_image


def canvas(size=400):
    return np.zeros((size, size), dtype=np.uint8)


def draw_segment(img, p1, p2, thickness=2):
    cv2.line(img, (int(round(p1[0])), int(round(p1[1]))),
              (int(round(p2[0])), int(round(p2[1]))), 255, thickness)


def test_collinear_pair_found_with_low_residual():
    img = canvas()
    draw_segment(img, (50, 200), (150, 200))
    draw_segment(img, (190, 200), (290, 200))
    diagonal = float(np.hypot(*img.shape))

    segments = detect_lines(img)
    assert len(segments) >= 2
    pairs = find_collinear_pairs(segments, image_diagonal=diagonal)
    assert len(pairs) >= 1

    residuals = [pair_residual(segments[i], segments[j]) for i, j in pairs]
    best = min(residuals, key=lambda r: r["angle_residual_deg"] + r["offset_residual_px"])
    assert best["angle_residual_deg"] < 2.0
    assert best["offset_residual_px"] / diagonal < 0.0075


def test_angular_offset_rejected_below_threshold_accepted_above():
    img = canvas()
    draw_segment(img, (50, 200), (150, 200))
    angle_rad = np.radians(10)
    start = (190, 200)
    end = (start[0] + 100 * np.cos(angle_rad), start[1] + 100 * np.sin(angle_rad))
    draw_segment(img, start, end)
    diagonal = float(np.hypot(*img.shape))

    segments = detect_lines(img)
    assert len(segments) >= 2

    strict_pairs = find_collinear_pairs(segments, angle_thresh_deg=3.0, image_diagonal=diagonal)
    assert len(strict_pairs) == 0

    # perp_thresh loosened too: a 10deg rotation over 100px already drifts the
    # midpoint ~8.7px off the first segment's line, past the default perp
    # threshold -- this test isolates the angle boundary, not the perp one.
    loose_pairs = find_collinear_pairs(segments, angle_thresh_deg=15.0, perp_thresh_frac=0.1,
                                        image_diagonal=diagonal)
    assert len(loose_pairs) >= 1
    residuals = [pair_residual(segments[i], segments[j])["angle_residual_deg"] for i, j in loose_pairs]
    assert any(abs(r - 10.0) < 2.0 for r in residuals)


def test_perpendicular_offset_measured_independently_of_angle():
    img = canvas()
    draw_segment(img, (50, 200), (150, 200))
    draw_segment(img, (190, 220), (290, 220))  # parallel, offset by 20px, no angle
    diagonal = float(np.hypot(*img.shape))

    segments = detect_lines(img)
    assert len(segments) >= 2

    pairs = find_collinear_pairs(segments, perp_thresh_frac=0.05, image_diagonal=diagonal)
    assert len(pairs) >= 1
    residual = pair_residual(segments[pairs[0][0]], segments[pairs[0][1]])
    assert residual["angle_residual_deg"] < 2.0
    assert abs(residual["offset_residual_px"] - 20.0) < 4.0


def test_non_collinear_segments_not_paired():
    img = canvas()
    draw_segment(img, (50, 200), (150, 200))
    draw_segment(img, (200, 50), (200, 150))  # perpendicular
    diagonal = float(np.hypot(*img.shape))

    segments = detect_lines(img)
    pairs = find_collinear_pairs(segments, image_diagonal=diagonal)
    assert len(pairs) == 0


def test_overlapping_segments_excluded_as_detector_fragmentation():
    # Constructed directly: forcing LSD to fragment one real line is unreliable,
    # and this case exists specifically to validate the non-overlap test itself.
    seg_i = ((50.0, 200.0), (150.0, 200.0))
    seg_j = ((120.0, 200.0), (220.0, 200.0))  # overlaps seg_i on the shared axis
    diagonal = float(np.hypot(400, 400))
    pairs = find_collinear_pairs([seg_i, seg_j], image_diagonal=diagonal)
    assert len(pairs) == 0


def test_gap_beyond_max_frac_excluded():
    img = canvas(size=800)
    draw_segment(img, (50, 400), (150, 400))
    draw_segment(img, (550, 400), (650, 400))  # gap of 400px, diagonal ~1131
    diagonal = float(np.hypot(*img.shape))

    segments = detect_lines(img)
    assert len(segments) >= 2
    pairs = find_collinear_pairs(segments, image_diagonal=diagonal)
    assert len(pairs) == 0


def test_end_to_end_occluded_line_scores_low_residual():
    img = canvas()
    draw_segment(img, (50, 200), (350, 200))
    cv2.rectangle(img, (150, 170), (250, 230), 0, thickness=-1)  # occlude the middle

    result = score_image(img)
    assert result.get("status") != "insufficient_structure"
    assert result["num_pairs"] >= 1
    assert result["best_score"] < 1.0
