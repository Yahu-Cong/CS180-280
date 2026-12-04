import unittest

import numpy as np

from plane_reprojection.geometry import (
    backproject,
    fit_plane,
    intersect_three_planes,
    intersection_line,
    project_line,
    score_edge,
)
from plane_reprojection.synthetic import scene


class GeometryTests(unittest.TestCase):
    def test_backprojection_roundtrip(self):
        _, K, _ = scene()
        uv = np.array([[20.0, 25.0], [160.0, 120.0], [300.0, 200.0]])
        xyz = backproject(uv, np.array([2.0, 3.0, 4.0]), K)
        pixels = xyz @ K.T

        np.testing.assert_allclose(pixels[:, :2] / pixels[:, 2:], uv)

    def test_consistent_planes(self):
        self.assertLess(score_edge(*scene())["score"], 1e-10)

    def test_known_displacement(self):
        # Equality 4/(1-.5x) = 4.5/(1+.5x) gives x=.5/4.25.
        result = score_edge(*scene(offset=0.5))
        self.assertAlmostEqual(result["median_distance_px"], 260 * 0.5 / 4.25, places=7)

    def test_robust_to_outliers(self):
        self.assertLess(
            score_edge(*scene(noise=0.003, outliers=0.2))["median_distance_px"], 1.0
        )

    def test_depth_scale_invariance(self):
        depth, K, ann = scene(offset=0.3)

        self.assertAlmostEqual(
            score_edge(depth, K, ann)["score"],
            score_edge(depth * 7, K, ann)["score"],
            places=9,
        )

    def test_edge_depth_is_not_used(self):
        depth, K, ann = scene()
        depth[:, 145:175] = np.nan

        self.assertLess(score_edge(depth, K, ann)["score"], 1e-10)

    def test_parallel_rejected(self):
        with self.assertRaisesRegex(ValueError, "parallel"):
            intersection_line([0, 0, 1, -3], [0, 0, 1, -4])

    def test_line_through_camera_rejected(self):
        with self.assertRaisesRegex(ValueError, "degenerate"):
            project_line(np.zeros(3), np.array([0.0, 1, 0]), np.eye(3))

    def test_three_plane_vertex(self):
        np.testing.assert_allclose(
            intersect_three_planes([[1, 0, 0, -1], [0, 1, 0, -2], [0, 0, 1, -3]]),
            [1, 2, 3],
        )

    def test_missing_depth_rejected(self):
        depth, K, ann = scene()
        depth[:] = np.nan

        with self.assertRaisesRegex(ValueError, "insufficient"):
            score_edge(depth, K, ann)

    def test_collinear_points_rejected(self):
        points = np.column_stack([np.linspace(0, 1, 100), np.zeros(100), np.ones(100)])

        with self.assertRaises(ValueError):
            fit_plane(points)


if __name__ == "__main__":
    unittest.main()
