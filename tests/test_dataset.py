"""Validate the curated CSV/JPEG contract, split isolation and lossless exports."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from plane_reprojection.dataset import COLUMNS, SOURCE_NAMES, audit, digest, metadata, prepare
from plane_reprojection.evaluate import summarize


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "dataset"
        self.root.mkdir()
        self.rows = []
        for group, split, bucket, count in [
            ("c0000", "train", 20, 2), ("c0001", "train", 50, 1),
            ("c0002", "val", 70, 1), ("c0003", "test", 90, 1),
        ]:
            for source in SOURCE_NAMES:
                for instance in range(count):
                    index = len(self.rows)
                    path = f"{split}/{group}/{source}_{instance}.jpg"
                    target = self.root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (256, 256), (index * 7, index * 3, 230)).save(target, quality=95)
                    self.rows.append(dict(
                        split=split, caption_group=group, source=source,
                        instance=instance, path=path,
                        source_shard="data/train-00000-of-00007.parquet",
                        source_row=index, caption_bucket=bucket,
                    ))
        self.write_metadata()

    def write_metadata(self):
        with (self.root / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)

    def test_audit_counts_instances_and_allows_duplicates_within_split(self):
        (self.root / "val/.DS_Store").write_bytes(b"macOS folder metadata")
        shutil.copyfile(self.root / "train/c0000/midjourney_0.jpg",
                        self.root / "train/c0001/midjourney_0.jpg")
        result = audit(self.root, self.base / "audit.json")
        self.assertTrue(result["valid"])
        self.assertEqual(result["records"], 30)
        self.assertEqual(result["caption_group_size_counts"], {6: 3, 12: 1})
        self.assertEqual(result["by_split"], {"train": 18, "val": 6, "test": 6})
        self.assertEqual(result["by_split_source"]["train/midjourney6"], 3)
        self.assertEqual(result["image_dimensions"], {"256x256": 30})
        self.assertEqual(result["extra_duplicate_copies"], 1)
        self.assertEqual(result["cross_split_duplicate_sets"], [])
        self.assertEqual(result["ignored_non_image_files"], ["val/.DS_Store"])

    def test_cross_split_duplicate_blocks_preparation(self):
        shutil.copyfile(self.root / "train/c0000/real_0.jpg", self.root / "test/c0003/real_0.jpg")
        self.assertFalse(audit(self.root)["valid"])
        with self.assertRaisesRegex(ValueError, "dataset_audit_failed"):
            prepare(self.root, self.base / "prepared", contact_sheets=False)
        self.assertFalse((self.base / "prepared").exists())

    def test_invalid_metadata_is_rejected(self):
        original = self.rows[0].copy()
        for field, value, message in [
            ("path", "../outside.jpg", "image_path_does_not_match_metadata"),
            ("source", "unknown", "invalid_split_or_source"),
            ("source_shard", "data/test-00000-of-00008.parquet", "original_test"),
            ("source_row", -1, "invalid_metadata_integer"),
            ("caption_bucket", 100, "invalid_metadata_integer"),
        ]:
            with self.subTest(field=field):
                self.rows[0] = {**original, field: value}
                self.write_metadata()
                with self.assertRaisesRegex(ValueError, message):
                    metadata(self.root)
        self.rows[0] = original
        self.rows.append(original.copy())
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "duplicate_path_or_original_record"):
            metadata(self.root)

    def test_caption_group_cannot_cross_splits_or_lose_a_source(self):
        original = self.rows[0].copy()
        self.rows[0].update(split="val", path="val/c0000/real_0.jpg")
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "caption_group_crosses_splits"):
            metadata(self.root)
        self.rows[0] = original
        self.rows.pop()
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "incomplete_source_instances"):
            metadata(self.root)

    def test_audit_reports_missing_unlisted_and_invalid_images(self):
        missing = self.root / self.rows[0]["path"]
        missing.unlink()
        Image.new("RGB", (128, 256)).save(self.root / self.rows[1]["path"])
        (self.root / self.rows[2]["path"]).write_bytes(b"not an image")
        Image.new("RGB", (256, 256)).save(self.root / "train/extra.jpg")
        result = audit(self.root)
        self.assertFalse(result["valid"])
        self.assertEqual(result["missing_files"], [self.rows[0]["path"]])
        self.assertEqual(result["unlisted_files"], ["train/extra.jpg"])
        self.assertEqual(len(result["image_errors"]), 2)

    def test_prepare_keeps_all_instances_and_exact_jpeg_bytes(self):
        output = self.base / "prepared"
        selected = prepare(self.root, output)
        self.assertEqual(len(selected), 18)
        self.assertEqual({r["split"] for r in selected}, {"train"})
        self.assertEqual(sum(r["source"] == "midjourney6" for r in selected), 3)
        self.assertEqual(sum(r["instance"] == 1 for r in selected), 6)
        for r in selected:
            self.assertEqual((output / r["image"]).read_bytes(), (self.root / r["path"]).read_bytes())
            self.assertEqual(r["image_sha256"], digest(output / r["image"]))
            self.assertEqual(r["caption_id"], r["caption_group"])
            self.assertNotIn("caption", r)
            self.assertNotIn(r["dataset_source"], r["image"])
        template = json.loads((output / "annotation_template.json").read_text())
        self.assertEqual({r["id"] for r in template}, {r["id"] for r in selected})
        self.assertTrue(all(set(r) == {"id", "status", "reason", "edges"} for r in template))
        self.assertEqual(len(list(output.glob("blind_contact_*.jpg"))), 2)
        self.assertEqual(json.loads((output / "sampling.json").read_text())["omitted_instance_records"], 0)

    def test_split_sampling_is_reproducible_and_first_instance_is_explicit(self):
        first = prepare(self.root, self.base / "a", groups=1, seed=7, contact_sheets=False)
        self.rows.reverse()
        self.write_metadata()
        second = prepare(self.root, self.base / "b", groups=1, seed=7, contact_sheets=False)
        self.assertEqual(first, second)
        output = self.base / "first"
        selected = prepare(self.root, output, instances="first", contact_sheets=False)
        self.assertEqual(len(selected), 12)
        self.assertTrue(all(r["instance"] == 0 for r in selected))
        self.assertEqual(json.loads((output / "sampling.json").read_text())["omitted_instance_records"], 6)
        for split in ("val", "test"):
            selected = prepare(self.root, self.base / split, split=split, contact_sheets=False)
            self.assertEqual(len(selected), 6)
            self.assertEqual({r["split"] for r in selected}, {split})

    def test_prepare_protects_existing_output_and_rejects_bad_group_counts(self):
        output = self.base / "prepared"
        output.mkdir()
        marker = output / "annotations.json"
        marker.write_text("keep my annotations")
        with self.assertRaisesRegex(ValueError, "output_must_be_empty"):
            prepare(self.root, output)
        self.assertEqual(marker.read_text(), "keep my annotations")
        for count, message in [(0, "groups_must_be_positive"), (3, "not_enough_caption_groups")]:
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, message):
                prepare(self.root, self.base / "new", groups=count)
        with self.assertRaisesRegex(ValueError, "output_must_be_outside_dataset"):
            prepare(self.root, self.root / "prepared")

    def test_audit_cli_returns_failure_and_writes_report(self):
        (self.root / self.rows[0]["path"]).unlink()
        output = self.base / "audit.json"
        result = subprocess.run([
            sys.executable, "-m", "plane_reprojection.dataset", "audit",
            "--root", str(self.root), "--output", str(output),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(json.loads(output.read_text())["valid"])

    def test_prepared_manifest_runs_through_scoring_and_evaluation(self):
        output = self.base / "prepared"
        selected = prepare(self.root, output, contact_sheets=False)
        annotations = [{"id": r["id"], "status": "ineligible", "reason": "fixture", "edges": []} for r in selected]
        (output / "annotations.json").write_text(json.dumps(annotations))
        subprocess.run([
            sys.executable, "-m", "plane_reprojection.run", "--sample", str(output),
            "--annotations", str(output / "annotations.json"), "--output", str(output / "scores"),
        ], check=True, capture_output=True)
        scores = [json.loads(line) for line in (output / "scores/scores.jsonl").read_text().splitlines()]
        result = summarize(scores, iterations=10)
        self.assertEqual(len(scores), 18)
        self.assertEqual(result["coverage"]["real"]["total"], 3)
        self.assertEqual(result["coverage"]["midjourney6"]["total"], 3)
        self.assertIsNone(result["matched_comparisons"]["sd21"]["score"]["auroc"])


if __name__ == "__main__":
    unittest.main()
