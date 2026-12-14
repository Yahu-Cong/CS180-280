"""Render a handful of "works" and "fails" examples for the report: draws the
detected line segments and candidate collinear pairs on the actual image, so
you can see *why* the score came out the way it did.

Declared direction (PROTOCOL_COLLINEARITY.md): lower mean_score = predicted
real, higher = predicted generated.
"""
import argparse
import json
import os

import cv2
import numpy as np

from collinearity_geometry import detect_lines, find_collinear_pairs
from run_collinearity import SETTINGS


def scored_records(records):
    return [r for r in records if "mean_score" in r]


def pick_examples(records):
    scored = scored_records(records)
    real = [r for r in scored if r["generator"] == "real"]
    generated = [r for r in scored if r["generator"] != "real"]

    real_sorted = sorted(real, key=lambda r: r["mean_score"])
    gen_sorted = sorted(generated, key=lambda r: r["mean_score"])

    return {
        "works_real_low_score": real_sorted[0],
        "works_generated_high_score": gen_sorted[-1],
        "fails_real_high_score": real_sorted[-1],
        "fails_generated_low_score": gen_sorted[0],
    }


def render(images_root, record, out_path, label_in_image=True):
    full_path = os.path.join(images_root, record["path"])
    bgr = cv2.imread(full_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    segments = detect_lines(gray, min_length_frac=SETTINGS["min_length_frac"])
    diagonal = float(np.hypot(*gray.shape[:2]))
    pairs = find_collinear_pairs(
        segments,
        angle_thresh_deg=SETTINGS["angle_thresh_deg"],
        perp_thresh_frac=SETTINGS["perp_thresh_frac"],
        min_gap_frac=SETTINGS["min_gap_frac"],
        max_gap_frac=SETTINGS["max_gap_frac"],
        image_diagonal=diagonal,
    )

    canvas = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for (x1, y1), (x2, y2) in segments:
        cv2.line(canvas, (int(x1 * 2), int(y1 * 2)), (int(x2 * 2), int(y2 * 2)), (255, 180, 0), 1)
    paired_indices = {i for pair in pairs for i in pair}
    for i, j in pairs:
        for idx in (i, j):
            (x1, y1), (x2, y2) = segments[idx]
            cv2.line(canvas, (int(x1 * 2), int(y1 * 2)), (int(x2 * 2), int(y2 * 2)), (0, 255, 0), 2)
        mid_i = np.mean(segments[i], axis=0) * 2
        mid_j = np.mean(segments[j], axis=0) * 2
        cv2.line(canvas, tuple(mid_i.astype(int)), tuple(mid_j.astype(int)), (0, 0, 255), 1)

    if label_in_image:
        label = f"{record['generator']}  mean_score={record['mean_score']:.3f}  pairs={record['num_pairs']}"
        cv2.putText(canvas, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--no-label", action="store_true")
    args = parser.parse_args()

    records = [json.loads(line) for line in open(args.results)]
    examples = pick_examples(records)
    os.makedirs(args.out_dir, exist_ok=True)

    for name, record in examples.items():
        out_path = os.path.join(args.out_dir, f"{name}.png")
        render(args.images_root, record, out_path, label_in_image=not args.no_label)
        print(f"{name}: {record['path']} mean_score={record['mean_score']:.3f} -> {out_path}")


if __name__ == "__main__":
    main()
