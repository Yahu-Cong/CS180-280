"""Geometry in camera coordinates (x right, y down, z forward; depth is z)."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Settings:
    # 统一保存拟合质量阈值与采样规则；评分前固定，避免按来源标签调参。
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

    # K^-1 将像素 [u,v,1] 变为相机射线；缩放后令三维点的 Z 等于预测深度。
    # 因此输入必须是沿光轴的深度，而不是相机到点的欧氏距离。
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

    # 阈值按场景深度缩放，使整体深度尺度变化时，内点判定仍大致一致。
    scale = float(np.median(points[:, 2]))
    threshold = settings.distance_fraction * scale
    best = np.zeros(len(points), dtype=bool)

    # RANSAC：随机取三个点确定候选平面，保留支持点（内点）最多的候选。
    for _ in range(settings.iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        # 三点近乎共线时叉积接近零，无法稳定确定平面法向量。
        if length < 1e-10 * scale**2:
            continue

        normal /= length
        mask = np.abs((points - a) @ normal) < threshold
        if mask.sum() > best.sum():
            best = mask

    if best.sum() < settings.min_points or best.mean() < settings.min_inlier_fraction:
        raise ValueError("poor_plane_consensus")

    # 对内点做中心化 SVD；最小奇异值对应的方向就是平面法向量。
    # 重估两轮内点，避免最终平面只依赖最初随机抽到的三个点。
    for _ in range(2):
        center = points[best].mean(axis=0)
        _, singular, vh = np.linalg.svd(points[best] - center, full_matrices=False)
        # 若点云几乎只沿一个方向展开，即使点数足够也不能可靠拟合一个面。
        if singular[1] < 0.01 * singular[0]:
            raise ValueError("collinear_surface_samples")

        normal = vh[-1]
        offset = -normal @ center
        best = np.abs(points @ normal + offset) < threshold
        if (
            best.sum() < settings.min_points
            or best.mean() < settings.min_inlier_fraction
        ):
            raise ValueError("poor_plane_consensus")

    # 平面表示为 [nx, ny, nz, d]，满足 n·X+d=0；单位法向量使残差具有距离意义。
    return np.r_[normal, offset], {
        "points": len(points),
        "inlier_fraction": float(best.mean()),
        "median_residual_fraction": float(
            np.median(np.abs(points @ normal + offset)) / scale
        ),
    }


def intersection_line(plane1, plane2, min_angle_degrees=8.0):
    # 先归一化法向量和偏移量，使不同平面系数尺度下的夹角判断一致。
    normals = np.stack([plane1[:3], plane2[:3]]).astype(float)
    norms = np.linalg.norm(normals, axis=1)
    normals /= norms[:, None]
    offsets = np.array([plane1[3], plane2[3]]) / norms

    # 两个法向量的叉积沿交线方向；近乎平行的平面会让交线对误差极敏感。
    direction = np.cross(*normals)
    sine = np.linalg.norm(direction)
    if sine < np.sin(np.deg2rad(min_angle_degrees)):
        raise ValueError("nearly_parallel_planes")

    # 两个平面方程对三个未知量欠定；最小范数解给出交线上离相机原点最近的点。
    point = np.linalg.lstsq(normals, -offsets, rcond=None)[0]
    return point, direction / sine


def project_line(point, direction, K):
    # 三维交线和相机中心张成一个平面；K^-T 将其法向量转成图像直线系数。
    line = np.linalg.solve(np.asarray(K).T, np.cross(point, direction))
    norm = np.linalg.norm(line[:2])
    if norm < 1e-12 or not np.isfinite(line).all():
        raise ValueError("degenerate_line_projection")

    # 归一化为 sqrt(a²+b²)=1 后，|a*u+b*v+c| 就是像素到直线的垂直距离。
    return line / norm


def intersect_three_planes(planes):
    # 三平面交点满足 A·X=-d；条件数过大意味着交点不稳定，直接拒绝。
    planes = np.asarray(planes, dtype=float)
    if planes.shape != (3, 4) or np.linalg.cond(planes[:, :3]) > 1e5:
        raise ValueError("degenerate_vertex")

    return np.linalg.solve(planes[:, :3], -planes[:, 3])


def polygon_mask(size, polygon):
    # Pillow 的 size 是 (宽,高)，返回的 NumPy 掩码按 [行 v,列 u] 索引。
    mask = Image.new("1", size)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon], fill=1)
    return np.asarray(mask, dtype=bool)


def score_edge(depth, K, annotation, settings=Settings()):
    """Annotation contains two interior polygons and two visible edge endpoints."""
    depth = np.asarray(depth)
    h, w = depth.shape
    edge = np.asarray(annotation["edge"], dtype=float)
    if (
        edge.shape != (2, 2)
        or not np.isfinite(edge).all()
        or np.linalg.norm(edge[1] - edge[0]) < 10
    ):
        raise ValueError("invalid_edge")

    # 两个标注端点的齐次叉积给出参考直线，用于排除带和最终误差计算。
    observed = np.cross(np.r_[edge[0], 1], np.r_[edge[1], 1])
    observed /= np.linalg.norm(observed[:2])

    planes, quality = [], []
    if len(annotation["regions"]) != 2:
        raise ValueError("two_regions_required")

    for i, polygon in enumerate(annotation["regions"]):
        mask = polygon_mask((w, h), polygon) & np.isfinite(depth) & (depth > 0)
        v, u = np.nonzero(mask)
        # 仅使用平面内部的有效深度，并排除参考直线两侧 5 像素内的边界深度。
        # 不通过移动平面或相机来让预测交线贴合标注线。
        away = (
            np.abs(u * observed[0] + v * observed[1] + observed[2])
            >= settings.edge_gap_pixels
        )
        u, v = u[away], v[away]

        points = backproject(np.column_stack([u, v]), depth[v, u], K)
        plane, info = fit_plane(points, settings, settings.seed + i)
        planes.append(plane)
        quality.append(info)

    point, direction = intersection_line(*planes, settings.min_angle_degrees)
    line = project_line(point, direction, K)

    # 在线段上均匀取点，计算到预测无限直线的距离；中位数减弱局部误差影响。
    samples = np.linspace(edge[0], edge[1], settings.edge_samples)
    distances = np.abs(samples @ line[:2] + line[2])
    median = float(np.median(distances))

    return {
        # 除以图像对角线得到无量纲分数，同时保留像素误差以便直观解释。
        "score": median / np.hypot(w, h),
        "median_distance_px": median,
        "predicted_line": line.tolist(),
        "planes": [p.tolist() for p in planes],
        "plane_quality": quality,
        "intersection_point": point.tolist(),
        "intersection_direction": direction.tolist(),
    }
