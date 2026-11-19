"""Overlay: per-object implied H, horizon line, v_z direction. Mirrors
stage4/visualize_examples.py's approach of re-running the pipeline on the
fly for a chosen example (masks/geometry aren't cached in results.jsonl,
only scores are).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from ohc.camera import load_geocalib_model, calibrate_image
from ohc.detect import load_detector, segment_image
from ohc.score import build_objects, image_score
from ohc.geometry import dehomogenize


def render(images_root, rel_path, geo_model, det_model, out_path, upscale=2):
    full_path = os.path.join(images_root, rel_path)
    cal = calibrate_image(geo_model, full_path)
    dets = segment_image(det_model, full_path)
    objs, vz, lh = build_objects(dets, cal["K"], cal["g"], cal["gravity_uncertainty_rad"])
    s = image_score(objs)

    bgr = cv2.imread(full_path, cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    canvas = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_NEAREST)

    # horizon line across the image width
    a, b_, c_ = lh
    if abs(b_) > 1e-9:
        x0, x1 = 0, w
        y0 = -(a * x0 + c_) / b_
        y1 = -(a * x1 + c_) / b_
        cv2.line(canvas, (0, int(y0 * upscale)), (w * upscale, int(y1 * upscale)), (0, 200, 255), 1)

    colors = [(0, 255, 0), (255, 180, 0), (0, 0, 255), (255, 0, 255), (0, 255, 255), (255, 255, 0)]
    for i, o in enumerate(objs):
        color = colors[i % len(colors)]
        bx, by = (np.array(o["b"]) * upscale).astype(int)
        tx, ty = (np.array(o["t"]) * upscale).astype(int)
        cx, cy = (np.array(o["c"]) * upscale).astype(int)
        cv2.line(canvas, (bx, by), (tx, ty), color, 2)
        cv2.circle(canvas, (bx, by), 4, color, -1)
        cv2.circle(canvas, (tx, ty), 4, color, 2)
        cv2.line(canvas, (bx, by), (cx, cy), color, 1)
        label = f"{o['cls']} H={np.exp(o['logH']):.2f}m"
        cv2.putText(canvas, label, (bx + 6, by - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (bx + 6, by - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, canvas)
    return s, objs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--path", required=True, help="relative image path from manifest")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    geo = load_geocalib_model()
    det = load_detector()
    s, objs = render(args.images_root, args.path, geo, det, args.out)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
