"""Batch runner for the object-height-consistency method. Resumable JSONL,
mirrors stage4/run_collinearity.py's pattern.
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from ohc.camera import load_geocalib_model, calibrate_image
from ohc.detect import load_detector, segment_image
from ohc.score import build_objects, image_score, SIGMA_PX, SAME_CLASS_LOGSTD

SETTINGS = {
    "geocalib_weights": "pinhole",
    "detector": "yolov8s-seg.pt",
    "detector_conf": 0.25,
    "sigma_px": SIGMA_PX,
    "same_class_logstd": SAME_CLASS_LOGSTD,
    "min_mask_height_px": 16,
    "horizon_margin_px": 15,
}


def already_done(out_path):
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done.add(rec["path"])
                except Exception:
                    continue
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    geo = load_geocalib_model(SETTINGS["geocalib_weights"])
    det_model = load_detector(SETTINGS["detector"])

    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]

    done = already_done(args.out)
    out_f = open(args.out, "a")

    settings_path = args.out + ".settings.json"
    with open(settings_path, "w") as f:
        json.dump(SETTINGS, f, indent=2)

    t0 = time.time()
    n_processed = 0
    for i, row in enumerate(rows):
        rel_path = row["path"]
        if rel_path in done:
            continue
        full_path = os.path.join(args.images_root, rel_path)
        try:
            cal = calibrate_image(geo, full_path)
            dets = segment_image(det_model, full_path, conf=SETTINGS["detector_conf"])
            objs, vz, lh = build_objects(dets, cal["K"], cal["g"], cal["gravity_uncertainty_rad"])
            s = image_score(objs)
            record = {
                "path": rel_path,
                "generator": row["generator"],
                "caption_id": row.get("caption_id", row.get("id")),
                "gravity_uncertainty_rad": cal["gravity_uncertainty_rad"],
                **s,
            }
        except Exception as e:
            record = {"path": rel_path, "generator": row["generator"], "error": str(e)}
        out_f.write(json.dumps(record) + "\n")
        out_f.flush()
        n_processed += 1
        if n_processed % 100 == 0:
            elapsed = time.time() - t0
            rate = n_processed / elapsed
            print(f"{n_processed} processed, {rate:.2f} img/s, elapsed {elapsed:.0f}s", flush=True)

    out_f.close()
    print(f"done. {n_processed} newly processed.")


if __name__ == "__main__":
    main()
