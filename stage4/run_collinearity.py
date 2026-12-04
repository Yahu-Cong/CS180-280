"""Batch runner for the collinearity-across-occluders score. No --calibration
argument: this method never touches camera intrinsics, depth, or normals, so
it runs directly off raw images + the dataset's own metadata.csv.

Resumable JSONL append, same convention stage2/stage3 use: re-running with the
same --out skips paths already scored. Settings (frozen hyperparameters) are
dumped alongside for provenance.
"""
import argparse
import csv
import json
import os
import sys

import cv2

from collinearity_geometry import score_image

SETTINGS = {
    "angle_thresh_deg": 3.0,
    "perp_thresh_frac": 0.01,
    "min_gap_frac": 0.015,
    "max_gap_frac": 0.275,
    "min_length_frac": 0.02,
}


def already_scored(out_path):
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                done.add(json.loads(line)["path"])
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    done = already_scored(args.out)
    settings_path = os.path.splitext(args.out)[0] + ".settings.json"
    with open(settings_path, "w") as f:
        json.dump(SETTINGS, f, indent=2)

    skipped, scored = 0, 0
    with open(args.out, "a") as out_f:
        for row in rows:
            rel_path = row["path"]
            if rel_path in done:
                skipped += 1
                continue

            full_path = os.path.join(args.images_root, rel_path)
            gray = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                print(f"warning: could not read {full_path}", file=sys.stderr)
                continue

            result = score_image(gray, **SETTINGS)
            record = {
                "path": rel_path,
                "caption_id": row["caption_id"],
                "generator": row["generator"],
                "split": row["split"],
                **result,
            }
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()
            scored += 1

    print(f"scored {scored} images, skipped {skipped} already done, "
          f"settings written to {settings_path}")


if __name__ == "__main__":
    main()
