import unittest
from plane_reprojection.evaluate import auc, matched_metric, summarize


class EvaluationTests(unittest.TestCase):
    def test_auc_ties_and_direction(self):
        self.assertEqual(auc([1,1],[1,1]),.5)
        self.assertEqual(auc([0,1],[2,3]),1.)
        self.assertEqual(auc([2,3],[0,1]),0.)

    def test_single_group_has_no_ci(self):
        self.assertIsNone(matched_metric([0],[1],10)["ci95"])

    def test_missing_scores_preserve_coverage_and_matching(self):
        rows=[]
        for caption,source,score in [("a","real",0.),("a","sd21",1.),("b","real",0.),("b","sd21",None)]:
            rows.append(dict(caption_id=caption,source=source,score=score,image_sharpness=.5,
                             annotation_status="eligible",status="ok" if score is not None else "quality_rejected"))
        result=summarize(rows,10)
        self.assertEqual(result["coverage"]["sd21"]["coverage"],.5)
        self.assertEqual(result["matched_comparisons"]["sd21"]["score"]["caption_groups"],1)


if __name__=="__main__": unittest.main()
