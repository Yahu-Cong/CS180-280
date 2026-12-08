import unittest

from plane_reproj.dataset import SOURCES
from plane_reproj.protocol_evaluate import evaluate_protocol
from plane_reproj.report_vertex_faces import paired_comparison


def records():
    return [{'id':f'{g}_{s}','caption_group':f'c{g}','split':'test','source':s,
             'label':int(s!='real'),'instance':0,'score':(g%3)*.1+int(s!='real')*.05}
            for g in range(12) for s in SOURCES]


class VertexEvaluationTests(unittest.TestCase):
    def test_identical_scores_have_exact_zero_paired_difference(self):
        rows=records()
        result=paired_comparison(rows,rows,iterations=50)
        self.assertEqual(result['pooled']['delta']['difference'],0)
        self.assertEqual(result['pooled']['delta']['ci95'],[0,0])
        shared=evaluate_protocol(rows,iterations=50)
        self.assertAlmostEqual(result['pooled']['edge']['auroc'],shared['pooled']['auroc'])

    def test_common_set_excludes_missing_from_both_methods(self):
        rows=records()
        vertices=[dict(r) for r in rows]
        vertices[0]['score']=None
        result=paired_comparison(rows,vertices,iterations=50)
        self.assertEqual(result['images'],len(rows)-1)
        self.assertEqual(result['pooled']['delta']['difference'],0)

    def test_missing_generator_leaves_pooled_undefined(self):
        rows=records()
        for row in rows:
            if row['source']=='midjourney6':row['score']=None
        result=evaluate_protocol(rows,iterations=50)
        self.assertIsNone(result['per_generator']['midjourney6']['auroc'])
        self.assertIsNone(result['pooled']['auroc'])
        self.assertIsNone(result['pooled']['ci95'])


if __name__=='__main__':unittest.main()
