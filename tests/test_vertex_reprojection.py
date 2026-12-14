import unittest

import numpy as np

from plane_reproj.vertex_reprojection import (
    VertexSettings,
    propose_vertices,
)


class VertexReprojectionTests(unittest.TestCase):
    def test_convergent_lines_produce_one_rgb_only_vertex(self):
        edges = [
            {"edge": [[10, 10], [110, 110]], "rgb_length": 141.0},
            {"edge": [[10, 110], [110, 10]], "rgb_length": 141.0},
            {"edge": [[60, 0], [60, 120]], "rgb_length": 120.0},
        ]
        vertices = propose_vertices(edges)
        self.assertEqual(len(vertices), 1)
        np.testing.assert_allclose(vertices[0]["vertex"], [60, 60])

    def test_nonconvergent_lines_are_rejected(self):
        edges = [
            {"edge": [[10, 10], [110, 110]], "rgb_length": 141.0},
            {"edge": [[10, 110], [110, 10]], "rgb_length": 141.0},
            {"edge": [[180, 0], [180, 120]], "rgb_length": 120.0},
        ]
        self.assertEqual(propose_vertices(edges), [])

    def test_candidate_limit_and_order_do_not_use_scores(self):
        settings = VertexSettings()
        settings.max_vertices = 1
        edges = [
            {"edge": [[10, 10], [110, 110]], "rgb_length": 141.0},
            {"edge": [[10, 110], [110, 10]], "rgb_length": 141.0},
            {"edge": [[60, 0], [60, 120]], "rgb_length": 120.0},
        ]
        first = propose_vertices(edges, settings=settings)
        edges[0]["score"] = -1000
        edges[1]["score"] = 1000
        self.assertEqual(first, propose_vertices(edges, settings=settings))


if __name__ == "__main__":
    unittest.main()
