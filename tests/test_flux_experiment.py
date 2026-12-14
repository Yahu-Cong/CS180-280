import unittest
from plane_reproj.flux_experiment import evaluate_flux


class FluxEvaluationTests(unittest.TestCase):
    def test_all_reals_retained_and_missing_scores_not_imputed(self):
        rows=[{'caption_group':f'c{i}','source':s,'instance':0,'split':'test',
               'label':int(s=='flux'),'score':float(i+10*(s=='flux'))}
              for i in range(12) for s in ['real','flux']]
        rows[-1]['score']=None
        result=evaluate_flux(rows,iterations=100)
        self.assertEqual(result['sources']['real'],{'total':12,'scored':12})
        self.assertEqual(result['sources']['flux'],{'total':12,'scored':11})
        self.assertEqual(result['caption_groups'],12)
        self.assertGreater(result['auroc'],.95)
        self.assertEqual(result,evaluate_flux(rows,iterations=100))

    def test_duplicate_and_wrong_source_are_rejected(self):
        row={'caption_group':'c1','source':'real','instance':0,'split':'test','label':0,'score':1.}
        with self.assertRaises(ValueError):evaluate_flux([row,row])
        with self.assertRaises(ValueError):evaluate_flux([{**row,'source':'sd3'}])

    def test_missing_generator_does_not_create_auc(self):
        rows=[{'caption_group':'c1','source':s,'instance':0,'split':'test',
               'label':int(s=='flux'),'score':0. if s=='real' else None} for s in ['real','flux']]
        result=evaluate_flux(rows,iterations=10)
        self.assertIsNone(result['auroc'])
        self.assertIsNone(result['ci95'])
        self.assertEqual(result['valid_bootstrap_resamples'],0)


if __name__=='__main__':unittest.main()
