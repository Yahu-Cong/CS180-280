import unittest
import numpy as np
from PIL import Image, ImageDraw
from plane_reprojection.candidates import propose, depth_jump, score_candidates
from plane_reprojection.synthetic import scene
from plane_reprojection.evaluate import auc


class CandidateTests(unittest.TestCase):
    def test_empty_image_and_deterministic_rgb_proposals(self):
        image = Image.new('RGB', (256, 256), 'white')
        self.assertEqual(propose(image), [])
        ImageDraw.Draw(image).rectangle((50, 40, 180, 210), fill='gray')
        first = propose(image)
        self.assertEqual(first, propose(image))
        self.assertGreater(len(first), 0)
        self.assertLessEqual(len(first), 12)
        for ann in first:
            for polygon in ann['regions']:
                self.assertTrue((np.asarray(polygon) >= 0).all())
                self.assertTrue((np.asarray(polygon) <= 255).all())

    def test_geometry_and_occlusion_check(self):
        depth, K, annotation = scene()
        result = score_candidates(depth, K, [annotation])
        self.assertEqual(result['status'], 'ok')
        self.assertLess(result['score'], 1e-10)
        stepped = depth.copy()
        stepped[:, 160:] *= 2
        self.assertGreater(depth_jump(stepped, annotation['edge']), 0.1)
        result = score_candidates(stepped, K, [annotation])
        self.assertEqual(result['status'], 'quality_rejected')
        self.assertTrue(result['edges'][0]['geometry_passed'])
        self.assertEqual(result['edges'][0]['reason'], 'depth_discontinuity_possible_occlusion')
        self.assertEqual(score_candidates(depth, K, [])['status'], 'no_rgb_candidates')

    def test_parallel_texture_edge_is_rejected(self):
        depth, K, annotation = scene()
        result = score_candidates(np.full_like(depth, 4), K, [annotation])
        self.assertEqual(result['edges'][0]['reason'], 'nearly_parallel_planes')

    def test_rank_auc_matches_pairwise_with_ties(self):
        rng = np.random.default_rng(48)
        for n, m in [(1,1),(7,11),(200,130)]:
            real = rng.integers(0, 20, n)
            generated = rng.integers(0, 20, m)
            d = generated[:, None]-real[None, :]
            self.assertAlmostEqual(auc(real, generated), np.mean((d>0)+0.5*(d==0)), places=14)

if __name__ == '__main__':
    unittest.main()
