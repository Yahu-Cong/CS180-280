"""Phase 0a go/no-go check (per the plan): does a crude, purely-photometric
highlight-blob COUNT alone predict generator identity? If so, before any
real specular-consistency geometry is built, this would reproduce the same
resize-ratio confound that dominated stage4's line-count check -- small,
high-contrast highlight blobs are exactly the kind of fine high-frequency
detail that heavy downsampling (SD3/SDXL ~4x vs DALL-E3 ~1.05x) smears out.

No geometry, no illuminant estimation -- deliberately crude, to test the
confound in isolation before investing in the real method.
"""
import csv
import sys
from collections import defaultdict

import cv2
import numpy as np


def count_highlight_blobs(bgr, v_thresh=235, s_thresh=40, min_area=2):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = ((v >= v_thresh) & (s <= s_thresh)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    count = 0
    total_area = 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            count += 1
            total_area += area
    return count, total_area


def auroc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def main():
    manifest = sys.argv[1] if len(sys.argv) > 1 else "../coco_indoor_trainval/metadata.csv"
    images_root = sys.argv[2] if len(sys.argv) > 2 else "../coco_indoor_trainval"

    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))

    by_gen_count = defaultdict(list)
    by_gen_area = defaultdict(list)
    n_done = 0
    for r in rows:
        path = f"{images_root}/{r['path']}"
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        count, area = count_highlight_blobs(bgr)
        by_gen_count[r["generator"]].append(count)
        by_gen_area[r["generator"]].append(area)
        n_done += 1
        if n_done % 2000 == 0:
            print(f"{n_done} processed", flush=True)

    print(f"\ntotal processed: {n_done}\n")
    print("=== median highlight-blob count per generator ===")
    for g in sorted(by_gen_count):
        c = by_gen_count[g]
        print(f"  {g:12s} median={np.median(c):6.1f} mean={np.mean(c):6.1f} n={len(c)}")

    reals_count = by_gen_count["real"]
    reals_area = by_gen_area["real"]
    print("\n=== AUROC: raw highlight-blob COUNT alone predicting generator ===")
    worst = 0.0
    for g in sorted(by_gen_count):
        if g == "real":
            continue
        labels = [0] * len(reals_count) + [1] * len(by_gen_count[g])
        scores = reals_count + by_gen_count[g]
        a = auroc(labels, scores)
        print(f"  {g:12s} AUROC(count) = {a:.3f}")
        worst = max(worst, abs(a - 0.5))

    print("\n=== AUROC: raw highlight-blob total AREA alone predicting generator ===")
    for g in sorted(by_gen_area):
        if g == "real":
            continue
        labels = [0] * len(reals_area) + [1] * len(by_gen_area[g])
        scores = reals_area + by_gen_area[g]
        a = auroc(labels, scores)
        print(f"  {g:12s} AUROC(area)  = {a:.3f}")
        worst = max(worst, abs(a - 0.5))

    print(f"\nmax |AUROC - 0.5| across count/area/generator: {worst:.3f}")
    print("GREEN if <= 0.25 (i.e. AUROC <= 0.75), RED if > 0.25 on any generator")


if __name__ == "__main__":
    main()
