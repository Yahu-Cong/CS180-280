"""Geometry in camera coordinates (x right, y down, z forward; depth is z)."""

from dataclasses import asdict, dataclass
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Settings:
    seed: int = 180
    iterations: int = 256
    max_points: int = 2000
    min_points: int = 80
    distance_fraction: float = 0.015  # Point-to-plane threshold / median z.
    min_inlier_fraction: float = 0.60
    min_angle_degrees: float = 8.0
    edge_gap_pixels: float = 5.0
    edge_samples: int = 101


def backproject(uv, depth, K):
    """Back-project pixel centers using optical-axis depth, not ray distance."""
    uv, depth, K = np.asarray(uv), np.asarray(depth), np.asarray(K)
    if K.shape != (3, 3) or not np.isfinite(K).all() or abs(np.linalg.det(K)) < 1e-12:
        raise ValueError("invalid_intrinsics")
    rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T
    return rays * (depth / rays[:, 2])[:, None]


def fit_plane(points, settings=Settings(), seed=None):
    """Three-point RANSAC followed by centered SVD on the consensus set.

    Adapted from the sample -> residual -> consensus -> refit structure in
    Project 4 partb.py:RANSAC_homography; the fitted model here is a 3D plane.
    """
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    if len(points) < settings.min_points:
        raise ValueError("insufficient_surface_points")
    rng = np.random.default_rng(settings.seed if seed is None else seed)
    if len(points) > settings.max_points:
        points = points[rng.choice(len(points), settings.max_points, replace=False)]
    scale = float(np.median(points[:, 2]))
    threshold = settings.distance_fraction * scale
    best = np.zeros(len(points), dtype=bool)
    for _ in range(settings.iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-10 * scale**2:
            continue
        normal /= length
        mask = np.abs((points - a) @ normal) < threshold
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < settings.min_points or best.mean() < settings.min_inlier_fraction:
        raise ValueError("poor_plane_consensus")
    for _ in range(2):
        center = points[best].mean(axis=0)
        _, singular, vh = np.linalg.svd(points[best] - center, full_matrices=False)
        if singular[1] < 0.01 * singular[0]:
            raise ValueError("collinear_surface_samples")
        normal = vh[-1]
        offset = -normal @ center
        best = np.abs(points @ normal + offset) < threshold
        if best.sum() < settings.min_points or best.mean() < settings.min_inlier_fraction:
            raise ValueError("poor_plane_consensus")
    return np.r_[normal, offset], {
        "points": len(points), "inlier_fraction": float(best.mean()),
        "median_residual_fraction": float(np.median(np.abs(points @ normal + offset)) / scale),
    }


def intersection_line(plane1, plane2, min_angle_degrees=8.0):
    normals = np.stack([plane1[:3], plane2[:3]]).astype(float)
    norms = np.linalg.norm(normals, axis=1)
    normals /= norms[:, None]
    offsets = np.array([plane1[3], plane2[3]]) / norms
    direction = np.cross(*normals)
    sine = np.linalg.norm(direction)
    if sine < np.sin(np.deg2rad(min_angle_degrees)):
        raise ValueError("nearly_parallel_planes")
    point = np.linalg.lstsq(normals, -offsets, rcond=None)[0]
    return point, direction / sine


def project_line(point, direction, K):
    # The 3D line and camera center span a plane; K^-T maps its normal to a 2D line.
    line = np.linalg.solve(np.asarray(K).T, np.cross(point, direction))
    norm = np.linalg.norm(line[:2])
    if norm < 1e-12 or not np.isfinite(line).all():
        raise ValueError("degenerate_line_projection")
    return line / norm


def intersect_three_planes(planes):
    planes = np.asarray(planes, dtype=float)
    if planes.shape != (3, 4) or np.linalg.cond(planes[:, :3]) > 1e5:
        raise ValueError("degenerate_vertex")
    return np.linalg.solve(planes[:, :3], -planes[:, 3])


def polygon_mask(size, polygon):
    mask = Image.new("1", size)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon], fill=1)
    return np.asarray(mask, dtype=bool)


def score_edge(depth, K, annotation, settings=Settings()):
    """Annotation contains two interior polygons and two visible edge endpoints."""
    depth = np.asarray(depth)
    h, w = depth.shape
    edge = np.asarray(annotation["edge"], dtype=float)
    if edge.shape != (2, 2) or not np.isfinite(edge).all() or np.linalg.norm(edge[1]-edge[0]) < 10:
        raise ValueError("invalid_edge")
    observed = np.cross(np.r_[edge[0], 1], np.r_[edge[1], 1])
    observed /= np.linalg.norm(observed[:2])
    planes, quality = [], []
    if len(annotation["regions"]) != 2:
        raise ValueError("two_regions_required")
    for i, polygon in enumerate(annotation["regions"]):
        mask = polygon_mask((w, h), polygon) & np.isfinite(depth) & (depth > 0)
        v, u = np.nonzero(mask)
        away = np.abs(u * observed[0] + v * observed[1] + observed[2]) >= settings.edge_gap_pixels
        u, v = u[away], v[away]
        points = backproject(np.column_stack([u, v]), depth[v, u], K)
        plane, info = fit_plane(points, settings, settings.seed + i)
        planes.append(plane)
        quality.append(info)
    point, direction = intersection_line(*planes, settings.min_angle_degrees)
    line = project_line(point, direction, K)
    samples = np.linspace(edge[0], edge[1], settings.edge_samples)
    distances = np.abs(samples @ line[:2] + line[2])
    median = float(np.median(distances))
    return {
        "score": median / np.hypot(w, h), "median_distance_px": median,
        "predicted_line": line.tolist(), "planes": [p.tolist() for p in planes],
        "plane_quality": quality, "intersection_point": point.tolist(),
        "intersection_direction": direction.tolist(),
    }


def settings_dict(settings=Settings()):
    return asdict(settings)
