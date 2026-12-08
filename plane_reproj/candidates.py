"""RGB-only planar-edge proposals; candidates are not semantic corner ground truth."""

from dataclasses import asdict, dataclass

import numpy as np

from .geometry import polygon_mask, score_edge


@dataclass(frozen=True)
class CandidateSettings:
    max_edges: int = 12
    min_length: float = 32.0
    trim_fraction: float = 0.10
    inner_distance: float = 6.0
    outer_distance: float = 18.0
    min_region_pixels: int = 80
    max_depth_jump: float = 0.10


def propose(image, settings=CandidateSettings()):
    """Return deterministic line segments and two interior strips from RGB alone."""
    import cv2

    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = detector.detect(gray)[0]
    if detected is None:
        return []
    candidates = []
    for segment in detected.reshape(-1, 2, 2):
        # 固定端点次序、排序与近重复抑制；不读取深度和真实性标签。
        a, b = sorted(segment.astype(float).tolist())
        a, b = np.asarray(a), np.asarray(b)
        length = float(np.linalg.norm(b - a))
        if length < settings.min_length:
            continue
        direction = (b - a) / length
        normal = np.array([-direction[1], direction[0]])
        start = a + settings.trim_fraction * (b - a)
        end = b - settings.trim_fraction * (b - a)
        regions = []
        for sign in [-1, 1]:
            near = sign * settings.inner_distance * normal
            far = sign * settings.outer_distance * normal
            poly = np.stack([start + near, end + near, end + far, start + far])
            if (poly < 0).any() or (poly[:, 0] > w - 1).any() or (poly[:, 1] > h - 1).any():
                break
            if polygon_mask((w, h), poly).sum() < settings.min_region_pixels:
                break
            regions.append(poly.tolist())
        if len(regions) == 2:
            candidates.append({"edge": [start.tolist(), end.tolist()], "regions": regions,
                               "rgb_length": length, "kind": "automatic_unverified_planar_edge"})
    candidates.sort(key=lambda r: (-r["rgb_length"], *np.asarray(r["edge"]).ravel()))
    selected = []
    for candidate in candidates:
        edge = np.asarray(candidate["edge"])
        direction = edge[1] - edge[0]
        direction /= np.linalg.norm(direction)
        midpoint = edge.mean(axis=0)
        repeated = False
        for prior in selected:
            other = np.asarray(prior["edge"])
            tangent = other[1] - other[0]
            tangent /= np.linalg.norm(tangent)
            # 相近平行且中心距离近的线段多为同一条粗边的两侧，避免重复计分。
            if abs(tangent @ direction) > np.cos(np.deg2rad(8)) and np.linalg.norm(midpoint-other.mean(axis=0)) < 16:
                repeated = True
                break
        if not repeated:
            selected.append(candidate)
        if len(selected) == settings.max_edges:
            break
    return selected


def depth_jump(depth, edge):
    """Median relative depth change at +/-2 pixels; a heuristic for occlusion."""
    edge = np.asarray(edge, dtype=float)
    tangent = edge[1] - edge[0]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    centers = np.linspace(edge[0], edge[1], 31)
    values = []
    for sign in [-1, 1]:
        uv = np.rint(centers + sign * 2 * normal).astype(int)
        uv[:, 0] = np.clip(uv[:, 0], 0, depth.shape[1] - 1)
        uv[:, 1] = np.clip(uv[:, 1], 0, depth.shape[0] - 1)
        values.append(depth[uv[:, 1], uv[:, 0]])
    a, b = values
    valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if valid.sum() < 16:
        return float("inf")
    return float(np.median(np.abs(a[valid]-b[valid]) / ((a[valid]+b[valid])*0.5)))


def score_candidates(depth, K, candidates, settings=CandidateSettings()):
    """Preserve every candidate outcome and median-aggregate the accepted ones."""
    results = []
    for index, candidate in enumerate(candidates):
        result = {"candidate_index": index, "annotation": candidate, "status": "rejected"}
        try:
            geometry = score_edge(depth, K, candidate)
        except ValueError as exc:
            result.update(reason=str(exc), geometry_passed=False)
        else:
            jump = depth_jump(depth, candidate["edge"])
            result.update(**geometry, geometry_passed=True,
                          relative_depth_jump=jump if np.isfinite(jump) else None)
            if jump > settings.max_depth_jump:
                result["reason"] = "depth_discontinuity_possible_occlusion"
            else:
                result["status"] = "ok"
        results.append(result)
    scores = [r["score"] for r in results if r["status"] == "ok"]
    return {
        "status": "ok" if scores else ("quality_rejected" if candidates else "no_rgb_candidates"),
        "score": float(np.median(scores)) if scores else None,
        "candidate_count": len(candidates), "accepted_edges": len(scores),
        "geometry_passed_edges": sum(r["geometry_passed"] for r in results),
        "edges": results,
    }


def configuration():
    import cv2
    return {**asdict(CandidateSettings()), "opencv": cv2.__version__, "detector": "LSD_REFINE_STD",
            "selection": "RGB length only, never score", "semantic_verification": False}
