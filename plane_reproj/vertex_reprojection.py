"""Three-plane vertex reprojection on the frozen plane-edge experiment.

The primary edge experiment freezes RGB line proposals before depth inference.
This extension reuses those same proposals and fitted planes.  It proposes a
vertex only when three RGB line segments converge, then intersects one fitted
plane option from each line and measures the projected 3-D vertex error.  Plane
side assignments are enumerated and median-aggregated; no assignment is
selected by its final error.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import SOURCES, SPLITS
from .evaluate import auc
from .geometry import intersect_three_planes
from .protocol_evaluate import evaluate_protocol


class VertexSettings:
    """Parameters fixed independently of source labels and geometric scores."""

    max_vertices = 12
    convergence_radius_px = 12.0
    segment_tolerance_px = 16.0
    image_margin_px = 16.0
    min_line_angle_degrees = 8.0
    max_condition_number = 1e5


def _line_intersection(a, b):
    """Return the intersection of two 2-D infinite lines, or None."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    p, r = a[0], a[1] - a[0]
    q, s = b[0], b[1] - b[0]
    cross = float(r[0] * s[1] - r[1] * s[0])
    if abs(cross) < 1e-9:
        return None
    qp = q - p
    t = float((qp[0] * s[1] - qp[1] * s[0]) / cross)
    return p + t * r


def _segment_distance(point, segment):
    segment = np.asarray(segment, dtype=float)
    a, b = segment
    direction = b - a
    denom = float(direction @ direction)
    if denom <= 1e-12:
        return float(np.linalg.norm(point - a)), 0.0
    t = float((point - a) @ direction / denom)
    closest = a + np.clip(t, 0.0, 1.0) * direction
    return float(np.linalg.norm(point - closest)), t


def propose_vertices(edges, image_size=(256, 256), settings=VertexSettings()):
    """Propose RGB-only convergent triples from frozen line segments.

    The point is the median of the three pairwise intersections.  Lines must
    converge within a fixed radius, be close to their observed segments, and
    remain inside a fixed image margin.  Ranking uses line lengths only.
    """
    h, w = image_size[1], image_size[0]
    proposals = []
    for indices in itertools.combinations(range(len(edges)), 3):
        segments = [np.asarray(edges[i]["edge"], dtype=float) for i in indices]
        points = []
        valid = True
        for i, j in ((0, 1), (0, 2), (1, 2)):
            first, second = segments[i], segments[j]
            d1 = first[1] - first[0]
            d2 = second[1] - second[0]
            n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
            cosine = abs(float(d1 @ d2) / (n1 * n2))
            if cosine > math.cos(math.radians(settings.min_line_angle_degrees)):
                valid = False
                break
            point = _line_intersection(first, second)
            if point is None:
                valid = False
                break
            points.append(point)
        if not valid:
            continue
        points = np.asarray(points)
        vertex = np.median(points, axis=0)
        if np.max(np.linalg.norm(points - vertex, axis=1)) > settings.convergence_radius_px:
            continue
        if not (
            -settings.image_margin_px <= vertex[0] <= w - 1 + settings.image_margin_px
            and -settings.image_margin_px <= vertex[1] <= h - 1 + settings.image_margin_px
        ):
            continue
        distances = []
        parameters = []
        for segment in segments:
            distance, parameter = _segment_distance(vertex, segment)
            if distance > settings.segment_tolerance_px or not (
                -0.5 <= parameter <= 1.5
            ):
                valid = False
                break
            distances.append(distance)
            parameters.append(parameter)
        if not valid:
            continue
        proposals.append(
            {
                "vertex": vertex.tolist(),
                "line_indices": list(indices),
                "pairwise_intersections": points.tolist(),
                "max_pairwise_spread_px": float(np.max(np.linalg.norm(points - vertex, axis=1))),
                "segment_distances_px": distances,
                "segment_parameters": parameters,
                "rgb_length_sum": float(sum(float(e["rgb_length"]) for e in (edges[i] for i in indices))),
                "kind": "automatic_unverified_three_line_vertex",
            }
        )

    # Fixed RGB-only ordering and vertex NMS.  This selection never reads depth,
    # plane fits, source labels, or the eventual vertex residual.
    proposals.sort(key=lambda v: (-v["rgb_length_sum"], *v["vertex"], *v["line_indices"]))
    selected = []
    for proposal in proposals:
        point = np.asarray(proposal["vertex"])
        if any(np.linalg.norm(point - np.asarray(old["vertex"])) < 20.0 for old in selected):
            continue
        selected.append(proposal)
        if len(selected) >= settings.max_vertices:
            break
    return selected


def _normal_angle_ok(first, second, minimum):
    n1 = np.asarray(first[:3], dtype=float)
    n2 = np.asarray(second[:3], dtype=float)
    n1 /= np.linalg.norm(n1)
    n2 /= np.linalg.norm(n2)
    angle = math.degrees(math.asin(min(1.0, np.linalg.norm(np.cross(n1, n2)))))
    return angle >= minimum


def _project_point(point, K):
    point = np.asarray(point, dtype=float)
    if not np.isfinite(point).all() or point[2] <= 0:
        raise ValueError("vertex_behind_camera")
    projected = np.asarray(K, dtype=float) @ point
    if not np.isfinite(projected).all() or abs(projected[2]) < 1e-12:
        raise ValueError("degenerate_vertex_projection")
    uv = projected[:2] / projected[2]
    if not np.isfinite(uv).all():
        raise ValueError("degenerate_vertex_projection")
    return uv


def score_vertices(row, settings=VertexSettings()):
    """Score a saved primary-experiment row using three-plane vertices."""
    K = np.asarray(row["K"], dtype=float)
    raw_edges = row.get("edges", [])
    # Only edges passing the already-frozen geometry and depth-continuity checks
    # can supply plane options.  Candidate generation itself remains RGB-only.
    edges = []
    for edge in raw_edges:
        # Reuse every line whose two planes were fitted successfully.  The
        # primary edge score additionally rejects possible occlusion edges by
        # a depth-jump heuristic; a three-face vertex can legitimately contain
        # such a depth transition, so that post-fit rejection is not applied
        # here.  Plane fitting itself and its fixed quality thresholds remain
        # unchanged.
        if not edge.get("geometry_passed") or "planes" not in edge:
            continue
        annotation = edge["annotation"]
        edges.append({"edge": annotation["edge"], "rgb_length": annotation["rgb_length"],
                      "planes": edge["planes"]})

    raw_annotations = [
        {"edge": edge["edge"], "rgb_length": edge["rgb_length"]}
        for edge in edges
        if len(edge["edge"]) == 2
    ]
    vertices = propose_vertices(raw_annotations, settings=settings)
    vertex_results = []
    for proposal in vertices:
        indices = proposal["line_indices"]
        if any(edges[i]["planes"] is None for i in indices):
            vertex_results.append({**proposal, "status": "rejected", "reason": "missing_plane_fit"})
            continue
        valid_scores = []
        valid_details = []
        for sides in itertools.product((0, 1), repeat=3):
            planes = [edges[i]["planes"][side] for i, side in zip(indices, sides)]
            if any(
                not _normal_angle_ok(first, second, settings.min_line_angle_degrees)
                for first, second in itertools.combinations(planes, 2)
            ):
                continue
            matrix = np.asarray([plane[:3] for plane in planes], dtype=float)
            if np.linalg.cond(matrix) > settings.max_condition_number:
                continue
            try:
                point = intersect_three_planes(planes)
                projected = _project_point(point, K)
            except (ValueError, np.linalg.LinAlgError):
                continue
            error = float(np.linalg.norm(projected - np.asarray(proposal["vertex"])))
            if np.isfinite(error):
                valid_scores.append(error)
                valid_details.append({"sides": list(sides), "point": point.tolist(),
                                      "projected_vertex": projected.tolist(), "error_px": error})
        if valid_scores:
            median = float(np.median(valid_scores))
            vertex_results.append({**proposal, "status": "ok", "score": median / math.hypot(256, 256),
                                   "median_distance_px": median, "assignment_count": len(valid_scores),
                                   "assignments": valid_details})
        else:
            vertex_results.append({**proposal, "status": "rejected", "reason": "no_valid_plane_assignment"})
    scores = [v["score"] for v in vertex_results if v["status"] == "ok"]
    return {
        "status": "ok" if scores else ("quality_rejected" if vertices else "no_rgb_vertices"),
        "score": float(np.median(scores)) if scores else None,
        "candidate_count": len(vertices),
        "accepted_vertices": len(scores),
        "vertices": vertex_results,
    }


def _finite_score(row):
    value = row.get("score")
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def process_split(primary_folder, output_folder):
    primary = _read_jsonl(Path(primary_folder) / "scores.jsonl")
    output_folder.mkdir(parents=True, exist_ok=True)
    scored = []
    for index, row in enumerate(primary, 1):
        if row.get("status") == "inference_failed":
            result = {**row, "vertex_status": "inference_failed", "status": "inference_failed",
                      "score": None, "candidate_count": 0, "accepted_vertices": 0, "vertices": []}
        else:
            result = {**row, **score_vertices(row)}
            result["vertex_status"] = result["status"]
        scored.append(result)
        if index % 250 == 0 or index == len(primary):
            print(f"{primary_folder.name}: vertices {index}/{len(primary)}", flush=True)
    (output_folder / "scores.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in scored), encoding="utf-8"
    )
    # Use the exact shared evaluator used by the two-plane experiment:
    # all scored real images per generator, equal-weight pooled AUROC, and
    # caption-group bootstrap with seed 180.
    metrics = evaluate_protocol(scored, iterations=1000, seed=180)
    (output_folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    csv_path = output_folder / "scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["caption_group", "source", "instance", "score"])
        writer.writeheader()
        for row in scored:
            value = _finite_score(row)
            writer.writerow({"caption_group": row["caption_group"], "source": row["source"],
                             "instance": row.get("instance", 0),
                             "score": "" if value is None else format(value, ".17g")})
    return scored, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-root", type=Path, default=Path("results/intersection_reproj"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for split in SPLITS:
        _, metrics = process_split(args.primary_root / split, args.output / split)
        all_metrics[split] = metrics
    (args.output / "split_metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")
    test_metrics = all_metrics["test"]
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
