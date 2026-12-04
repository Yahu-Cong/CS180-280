import unittest

from plane_reprojection.evaluate import auc, matched_metric, summarize


class EvaluationTests(unittest.TestCase):
    def test_auc_ties_and_direction(self):
        self.assertEqual(auc([1, 1], [1, 1]), 0.5)
        self.assertEqual(auc([0, 1], [2, 3]), 1.0)
        self.assertEqual(auc([2, 3], [0, 1]), 0.0)

    def test_single_group_has_no_ci(self):
        self.assertIsNone(matched_metric([0], [1], 10)["ci95"])

    def test_missing_scores_preserve_coverage_and_matching(self):
        rows = []
        for caption, source, score in [
            ("a", "real", 0.0),
            ("a", "sd21", 1.0),
            ("b", "real", 0.0),
            ("b", "sd21", None),
        ]:
            rows.append(
                dict(
                    caption_id=caption,
                    source=source,
                    score=score,
                    image_sharpness=0.5,
                    annotation_status="eligible",
                    status="ok" if score is not None else "quality_rejected",
                )
            )

        result = summarize(rows, 10)
        self.assertEqual(result["coverage"]["sd21"]["coverage"], 0.5)
        self.assertEqual(
            result["matched_comparisons"]["sd21"]["score"]["caption_groups"], 1
        )

    def test_multiple_instances_are_aggregated_by_caption_not_counted_as_pairs(self):
        rows = [
            dict(caption_id="a", source=source, instance=instance, split="val",
                 score=score, image_sharpness=score, annotation_status="eligible",
                 status="ok" if score is not None else "quality_rejected")
            for source, instance, score in [
                ("real", 0, 0.0), ("real", 1, 2.0),
                ("sd21", 0, 4.0), ("sd21", 1, 8.0), ("sd21", 2, None),
            ]
        ]
        result = summarize(rows, 10)
        metric = result["matched_comparisons"]["sd21"]["score"]
        self.assertEqual(metric["caption_groups"], 1)
        self.assertEqual(metric["median_real"], 1.0)
        self.assertEqual(metric["median_generated"], 6.0)
        self.assertIsNone(metric["ci95"])
        self.assertEqual(result["coverage"]["sd21"]["coverage"], 2 / 3)
        self.assertEqual(result["matched_comparisons"]["sd21"]["image_sharpness"], metric)
        with self.assertRaisesRegex(ValueError, "duplicate_source_instance"):
            summarize(rows + [rows[0]], 10)
        rows[-1]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "evaluate_one_split_at_a_time"):
            summarize(rows, 10)


if __name__ == "__main__":
    unittest.main()
