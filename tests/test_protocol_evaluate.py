import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from plane_reprojection.protocol_evaluate import evaluate_protocol, export_score_csv


class ProtocolEvaluationTests(unittest.TestCase):
    def _rows(self):
        rows = []
        scores = {
            "a": {"real": [0.0, 2.0], "sd21": [1.0, 3.0]},
            "b": {"real": [4.0], "sd21": [5.0]},
        }
        for group, sources in scores.items():
            for source, values in sources.items():
                for instance, score in enumerate(values):
                    rows.append(
                        {
                            "split": "test",
                            "caption_group": group,
                            "source": source,
                            "label": int(source != "real"),
                            "instance": instance,
                            "score": score,
                        }
                    )
        rows.extend(
            [
                {
                    "split": "test",
                    "caption_group": "a",
                    "source": "sdxl",
                    "label": 1,
                    "instance": 0,
                    "score": 2.0,
                },
                {
                    "split": "test",
                    "caption_group": "a",
                    "source": "sd3",
                    "label": 1,
                    "instance": 0,
                    "score": 2.0,
                },
                {
                    "split": "test",
                    "caption_group": "a",
                    "source": "dalle3",
                    "label": 1,
                    "instance": 0,
                    "score": 2.0,
                },
                {
                    "split": "test",
                    "caption_group": "a",
                    "source": "midjourney6",
                    "label": 1,
                    "instance": 0,
                    "score": 2.0,
                },
            ]
        )
        return rows

    def test_compares_each_generator_with_all_real_images(self):
        result = evaluate_protocol(self._rows(), iterations=30, seed=7)
        metric = result["per_generator"]["sd21"]
        # All-real vs all-sd21 comparisons: six wins out of nine, including the
        # two instances in group a as individual image scores.
        self.assertAlmostEqual(metric["auroc"], 2 / 3)
        self.assertEqual(metric["real_images"], 3)
        self.assertEqual(metric["generated_images"], 3)

    def test_cluster_bootstrap_and_equal_generator_pool(self):
        rows = self._rows()
        first = evaluate_protocol(rows, iterations=30, seed=7)
        second = evaluate_protocol(rows, iterations=30, seed=7)
        self.assertEqual(first, second)
        self.assertAlmostEqual(
            first["pooled"]["auroc"],
            sum(x["auroc"] for x in first["per_generator"].values()) / 5,
        )
        self.assertGreater(first["pooled"]["valid_bootstrap_resamples"], 0)
        self.assertLessEqual(first["pooled"]["valid_bootstrap_resamples"], 30)

    def test_unscored_rows_remain_in_coverage_accounting(self):
        rows = self._rows()
        rows.append(
            {
                "split": "test",
                "caption_group": "b",
                "source": "dalle3",
                "label": 1,
                "instance": 0,
                "score": None,
            }
        )
        result = evaluate_protocol(rows, iterations=10)
        self.assertEqual(result["total_images"], 11)
        self.assertEqual(result["scored_images"], 10)
        self.assertEqual(result["unscored_by_source"]["dalle3"], 1)

    def test_csv_keeps_each_image_and_leaves_undefined_score_empty(self):
        rows = self._rows()
        rows.append(
            {
                "caption_group": "b",
                "source": "sd21",
                "instance": 2,
                "score": None,
            }
        )
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test_scores.csv"
            export_score_csv(rows, path)
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                exported = list(reader)
            self.assertEqual(
                reader.fieldnames,
                ["caption_group", "source", "instance", "score"],
            )
            self.assertEqual(len(exported), len(rows))
            self.assertEqual(exported[-1]["score"], "")


if __name__ == "__main__":
    unittest.main()
