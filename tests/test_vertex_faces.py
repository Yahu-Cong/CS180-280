import unittest

import numpy as np

from plane_reproj.vertex_faces import (
    JunctionSettings, coverage_rank, junctions_from_segments, score_vertex, sector_pixels,
)


def scene(offset=0):
    angles = np.deg2rad([0, 120, 240])
    center = np.array([128., 128.])
    ann = {'vertex':center.tolist(), 'angles':angles.tolist(),
           'rays':[[center.tolist(), (center+80*np.array([np.cos(a),np.sin(a)])).tolist()] for a in angles]}
    K=np.array([[200.,0,128],[0,200.,128],[0,0,1]])
    v,u=np.indices((256,256))
    theta=np.mod(np.arctan2(v-128,u-128),2*np.pi)
    depth=np.zeros((256,256))
    for i in range(3):
        a=angles[i]+np.pi/3
        mask=np.mod(theta-angles[i],2*np.pi)<2*np.pi/3
        d=4.+(offset if i==0 else 0)
        z=d/(1+.4*np.cos(a)*(u-128)/200+.4*np.sin(a)*(v-128)/200)
        depth[mask]=z[mask]
    return depth,K,ann


class VertexFacesTests(unittest.TestCase):
    def test_exact_three_face_vertex_and_depth_scale(self):
        depth,K,ann=scene()
        result=score_vertex(depth,K,ann,32)
        self.assertLess(result['distance_px'],1e-8)
        np.testing.assert_allclose(result['intersection_point'],[0,0,4],atol=1e-8)
        scaled=score_vertex(depth*7,K,ann,32)
        self.assertLess(scaled['distance_px'],1e-8)

    def test_displaced_third_plane_increases_error(self):
        result=score_vertex(*scene(offset=.3),32)
        self.assertGreater(result['distance_px'],10)

    def test_regions_disjoint_and_boundary_depth_not_used(self):
        depth,K,ann=scene()
        regions=sector_pixels(ann,depth.shape,32)
        sets=[set(map(tuple,uv)) for uv in regions]
        self.assertTrue(all(len(s)>=80 for s in sets))
        self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
        # Missing central depth cannot pull the fitted intersection to the observed vertex.
        depth[120:137,120:137]=np.nan
        self.assertLess(score_vertex(depth,K,ann,32)['distance_px'],1e-8)

    def test_Y_detected_T_and_X_rejected(self):
        _,_,ann=scene()
        proposals=junctions_from_segments(ann['rays'],(256,256))
        self.assertEqual(len(proposals),1)
        np.testing.assert_allclose(proposals[0]['vertex'],[128,128])
        t=[[[128,128],[40,128]],[[128,128],[210,128]],[[128,128],[128,210]]]
        self.assertEqual(junctions_from_segments(t,(256,256)),[])
        x=[[[40,128],[210,128]],[[128,40],[128,210]],[[40,40],[210,210]]]
        self.assertEqual(junctions_from_segments(x,(256,256)),[])

    def test_short_disconnected_rays_recover_supported_vertex(self):
        center=np.array([128.,128.])
        directions=np.array([[np.cos(a),np.sin(a)] for a in np.deg2rad([0,120,240])])
        rays=[[center+12*d,center+32*d] for d in directions]
        self.assertEqual(junctions_from_segments(rays,(256,256),
                         JunctionSettings(min_length=32,endpoint_tolerance=8)),[])
        proposals=junctions_from_segments(rays,(256,256))
        self.assertEqual(len(proposals),1)
        np.testing.assert_allclose(proposals[0]['vertex'],center,atol=1e-8)

    def test_short_crossings_do_not_become_outward_rays(self):
        center=np.array([128.,128.])
        directions=np.array([[np.cos(a),np.sin(a)] for a in np.deg2rad([0,120,240])])
        crossings=[[center-10*d,center+10*d] for d in directions]
        self.assertEqual(junctions_from_segments(crossings,(256,256)),[])
        distant=[[center+30*d,center+50*d] for d in directions]
        self.assertEqual(junctions_from_segments(distant,(256,256)),[])

    def test_selection_prioritizes_underrepresented_source_not_auroc(self):
        def option(minimum,total,auroc,gap=16,length=16):
            return {'min_scored_per_source':minimum,
                    'metrics':{'scored_images':total,'pooled':{'auroc':auroc}},
                    'junction':{'endpoint_tolerance':gap,'min_length':length}}
        balanced=option(30,200,.45)
        skewed=option(10,400,.90)
        self.assertGreater(coverage_rank(balanced),coverage_rank(skewed))
        self.assertGreater(coverage_rank(option(30,200,.40,gap=8)),coverage_rank(balanced))


if __name__=='__main__':
    unittest.main()
