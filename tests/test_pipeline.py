"""Exercise the on-disk cache/annotation/score contract without downloading models."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from plane_reprojection.dataset import digest
from plane_reprojection.synthetic import scene


class PipelineTests(unittest.TestCase):
    def test_cli_preserves_missing_images_and_known_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            (root / "depth").mkdir()

            rows = []
            annotations = []
            for key, source, offset, status in [
                ("a", "real", 0, "eligible"),
                ("b", "sd21", 0.5, "eligible"),
                ("c", "sdxl", 0, "ineligible"),
            ]:
                depth, K, ann = scene(offset)

                image_path = root / "images" / f"{key}.jpg"
                Image.new("RGB", (320, 240), (100, 110, 120)).save(image_path)
                image_hash = digest(image_path)

                rows.append(
                    dict(
                        id=key,
                        source=source,
                        caption_id="caption",
                        image=f"images/{key}.jpg",
                        image_sha256=image_hash,
                    )
                )
                annotations.append(
                    dict(
                        id=key,
                        status=status,
                        reason="test fixture",
                        edges=[ann] if status == "eligible" else [],
                    )
                )
                np.savez(
                    root / "depth" / f"{key}.npz",
                    depth=depth,
                    K=K,
                    image_sha256=image_hash,
                )

            (root / "manifest.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (root / "annotations.json").write_text(json.dumps(annotations))

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "plane_reprojection.run",
                    "--sample",
                    str(root),
                    "--annotations",
                    str(root / "annotations.json"),
                    "--output",
                    str(root / "output"),
                ],
                check=True,
                capture_output=True,
            )

            records = [
                json.loads(l)
                for l in (root / "output/scores.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(records), 3)
            self.assertLess(records[0]["score"], 1e-10)
            self.assertAlmostEqual(
                records[1]["score"], (260 * 0.5 / 4.25) / 400, places=7
            )
            self.assertIsNone(records[2]["score"])
            self.assertEqual(records[2]["status"], "insufficient_structure")


if __name__ == "__main__":
    unittest.main()
