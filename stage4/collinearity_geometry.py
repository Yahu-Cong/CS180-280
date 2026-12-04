"""Collinearity-across-occluders geometry: pure functions, no I/O.

detect_lines/segments_to_lines are a self-contained LSD line detector, not an
import from stage3/vp_geometry.py -- stage3 does not exist in this repo or in
the teammate repo checked (alexandertsai/cs180-aigc-detection) as of this
writing. Dedupe against stage3's version once that lands, per SPEC_COLLINEARITY.md Sec 3.
"""
import numpy as np
import cv2


def detect_lines(gray, min_length_frac=0.02):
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
            segments.append(((float(x1), float(y1)), (float(x2), float(y2))))
    return segments


def segments_to_lines(segments):
    """Each segment -> homogeneous line (a, b, c) with a*x + b*y + c = 0, (a, b) unit normal."""
    lines = []
    for (x1, y1), (x2, y2) in segments:
        dx, dy = x2 - x1, y2 - y1
        norm = np.hypot(dx, dy)
        a, b = -dy / norm, dx / norm
        c = -(a * x1 + b * y1)
        lines.append((a, b, c))
    return lines


def _unit_direction(seg):
    (x1, y1), (x2, y2) = seg
    dx, dy = x2 - x1, y2 - y1
    norm = np.hypot(dx, dy)
    return np.array([dx / norm, dy / norm])


def _signed_distance(line, point):
    a, b, c = line
    x, y = point
    return a * x + b * y + c


def _midpoint(seg):
    (x1, y1), (x2, y2) = seg
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


def _project_onto_axis(point, origin, axis):
    return float(np.dot(np.asarray(point) - origin, axis))


def pair_residual(seg_i, seg_j):
    """Pure-geometry residuals. offset is in pixels, not frac -- normalizing by
    image diagonal needs the image size, which score_image has and this doesn't."""
    dir_i, dir_j = _unit_direction(seg_i), _unit_direction(seg_j)
    cos_angle = np.clip(abs(np.dot(dir_i, dir_j)), -1.0, 1.0)
    angle_residual_deg = float(np.degrees(np.arccos(cos_angle)))

    line_i, line_j = segments_to_lines([seg_i, seg_j])
    dist_from_i = abs(_signed_distance(line_i, _midpoint(seg_j)))
    dist_from_j = abs(_signed_distance(line_j, _midpoint(seg_i)))
    return {
        "angle_residual_deg": angle_residual_deg,
        "offset_residual_px": float((dist_from_i + dist_from_j) / 2),
    }


def find_collinear_pairs(segments, angle_thresh_deg=3.0, perp_thresh_frac=0.01,
                          min_gap_frac=0.015, max_gap_frac=0.275, image_diagonal=None):
    if image_diagonal is None:
        raise ValueError("image_diagonal is required to interpret the frac thresholds")

    perp_thresh = perp_thresh_frac * image_diagonal
    min_gap = min_gap_frac * image_diagonal
    max_gap = max_gap_frac * image_diagonal

    pairs = []
    for i in range(len(segments)):
        for j in range(i + 1, len(segments)):
            seg_i, seg_j = segments[i], segments[j]

            dir_i, dir_j = _unit_direction(seg_i), _unit_direction(seg_j)
            cos_angle = np.clip(abs(np.dot(dir_i, dir_j)), -1.0, 1.0)
            if np.degrees(np.arccos(cos_angle)) > angle_thresh_deg:
                continue

            line_i = segments_to_lines([seg_i])[0]
            if abs(_signed_distance(line_i, _midpoint(seg_j))) > perp_thresh:
                continue

            origin, axis = np.array(seg_i[0]), dir_i
            lo_i, hi_i = sorted(_project_onto_axis(p, origin, axis) for p in seg_i)
            lo_j, hi_j = sorted(_project_onto_axis(p, origin, axis) for p in seg_j)

            if hi_i < lo_j:
                gap = lo_j - hi_i
            elif hi_j < lo_i:
                gap = lo_i - hi_j
            else:
                continue  # overlap on the shared axis: detector fragmentation, not occlusion

            if not (min_gap <= gap <= max_gap):
                continue

            pairs.append((i, j))
    return pairs


def score_image(gray, angle_thresh_deg=3.0, perp_thresh_frac=0.01,
                 min_gap_frac=0.015, max_gap_frac=0.275, min_length_frac=0.02):
    segments = detect_lines(gray, min_length_frac=min_length_frac)
    if len(segments) < 2:
        return {"status": "insufficient_structure", "num_lines": len(segments), "num_pairs": 0}

    diagonal = float(np.hypot(*gray.shape[:2]))
    pairs = find_collinear_pairs(segments, angle_thresh_deg, perp_thresh_frac,
                                  min_gap_frac, max_gap_frac, image_diagonal=diagonal)
    if not pairs:
        return {"status": "insufficient_structure", "num_lines": len(segments), "num_pairs": 0}

    per_pair_scores = []
    for i, j in pairs:
        residual = pair_residual(segments[i], segments[j])
        normalized_angle = residual["angle_residual_deg"] / angle_thresh_deg
        normalized_offset = (residual["offset_residual_px"] / diagonal) / perp_thresh_frac
        per_pair_scores.append((normalized_angle + normalized_offset) / 2)

    return {
        "mean_score": float(np.mean(per_pair_scores)),
        "median_score": float(np.median(per_pair_scores)),
        "best_score": float(np.min(per_pair_scores)),
        "num_pairs": len(pairs),
        "num_lines": len(segments),
    }
