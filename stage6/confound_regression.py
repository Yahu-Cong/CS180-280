"""Quantify the two dataset-construction confounds (resize ratio, aspect
ratio) precisely, using continuous variables instead of a binary square/
non-square split, across the full 8,652-image dataset. No model inference --
reuses stage4's collinearity results and recomputes the stage6 Phase 0a
specular-highlight-blob proxy for every image (fast, CPU-only, classical CV).

stage4's results.jsonl lives only on the stage4-collinearity-impl branch
(never merged forward); fetch it first:
    git show stage4-collinearity-impl:results/stage4_coco_matched_collinearity/results.jsonl \
        > /tmp/stage4_results.jsonl

Usage:
    python3 confound_regression.py [metadata.csv] [images_root] [stage4_results.jsonl]
"""
import csv
import json
import sys

import cv2
import numpy as np
from scipy import stats


def count_highlight_blobs(bgr, v_thresh=235, s_thresh=40, min_area=2):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = ((v >= v_thresh) & (s <= s_thresh)).astype(np.uint8)
    n, _, stats_, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    count, total_area = 0, 0
    for i in range(1, n):
        area = stats_[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            count += 1
            total_area += area
    return count, total_area


def spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10:
        return None
    rho, p = stats.spearmanr(x[mask], y[mask])
    return rho, p, int(mask.sum())


def main():
    manifest = sys.argv[1] if len(sys.argv) > 1 else "../coco_indoor_trainval/metadata.csv"
    images_root = sys.argv[2] if len(sys.argv) > 2 else "../coco_indoor_trainval"
    stage4_path = sys.argv[3] if len(sys.argv) > 3 else "/tmp/stage4_results.jsonl"

    meta = list(csv.DictReader(open(manifest)))
    stage4 = {}
    try:
        stage4 = {json.loads(l)["path"]: json.loads(l) for l in open(stage4_path)}
    except FileNotFoundError:
        print(f"NOTE: {stage4_path} not found; skipping collin_mean_score/num_lines "
              f"columns (see module docstring for how to fetch it). Blob-proxy results "
              f"below are unaffected.\n")

    rows = []
    for r in meta:
        path = r["path"]
        ow, oh = int(r["orig_width"]), int(r["orig_height"])
        resize_ratio = max(ow, oh) / 256.0          # how much the long edge got downsampled
        aspect_ratio = max(ow, oh) / min(ow, oh)    # 1.0 = square, >1 = rectangular
        bgr = cv2.imread(f"{images_root}/{path}", cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        blob_count, blob_area = count_highlight_blobs(bgr)
        s4 = stage4.get(path, {})
        rows.append({
            "path": path, "generator": r["generator"],
            "resize_ratio": resize_ratio, "aspect_ratio": aspect_ratio,
            "is_nonsquare": int(ow != oh),
            "blob_count": blob_count, "blob_area": blob_area,
            "collin_mean_score": s4.get("mean_score"),
            "collin_num_lines": s4.get("num_lines"),
        })

    print(f"processed {len(rows)} images\n")

    y_keys = ["blob_count", "blob_area"]
    if stage4:
        y_keys += ["collin_mean_score", "collin_num_lines"]
    generators = sorted(set(r["generator"] for r in rows) - {"real"})

    print("=== Pooled across all images (crosses generator boundaries) ===")
    for yname in y_keys:
        y = [r[yname] for r in rows]
        for xname in ["resize_ratio", "aspect_ratio"]:
            x = [r[xname] for r in rows]
            res = spearman(x, y)
            if res:
                rho, p, n = res
                print(f"  {xname:14s} vs {yname:20s} rho={rho:+.3f}  p={p:.2e}  n={n}")
    print()

    print("=== Within REAL images only (isolates the mechanism from cross-generator identity) ===")
    real_rows = [r for r in rows if r["generator"] == "real"]
    print(f"  n_real = {len(real_rows)}")
    for yname in y_keys:
        y = [r[yname] for r in real_rows]
        for xname in ["resize_ratio", "aspect_ratio"]:
            x = [r[xname] for r in real_rows]
            res = spearman(x, y)
            if res:
                rho, p, n = res
                print(f"  {xname:14s} vs {yname:20s} rho={rho:+.3f}  p={p:.2e}  n={n}")
    print()

    def auroc(labels, scores):
        labels = np.asarray(labels)
        scores = np.asarray(scores, dtype=float)
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        diff = pos[:, None] - neg[None, :]
        return float(np.mean((diff > 0) + 0.5 * (diff == 0)))

    print("=== Square-real-only AUROC vs full-dataset AUROC, for the actual CONFOUND features ===")
    print("    (num_lines/blob_count/blob_area -- NOT collin_mean_score, which was never")
    print("    confound-driven; it sits near chance in both the full and square-only runs)")
    square_real_rows = [r for r in rows if r["path"] in {rr["path"] for rr in real_rows} and r["is_nonsquare"] == 0]
    for yname in ["blob_count", "blob_area"] + (["collin_num_lines"] if stage4 else []):
        real_full = [r[yname] for r in real_rows]
        real_sq = [r[yname] for r in square_real_rows]
        for g in generators:
            gen_vals = [r[yname] for r in rows if r["generator"] == g]
            a_full = auroc([0] * len(real_full) + [1] * len(gen_vals), real_full + gen_vals)
            a_sq = auroc([0] * len(real_sq) + [1] * len(gen_vals), real_sq + gen_vals)
            print(f"  {yname:18s} {g:12s} full={a_full:.3f}  square-real-only(n={len(real_sq)})={a_sq:.3f}")
    print()

    print("=== Partial regression: blob_count ~ log(resize_ratio) + is_nonsquare ===")
    generators = sorted(set(r["generator"] for r in rows) - {"real"})
    for g in generators:
        sub = [r for r in rows if r["generator"] in ("real", g)]
        X = np.column_stack([
            np.ones(len(sub)),
            np.log(np.array([r["resize_ratio"] for r in sub])),
            np.array([r["is_nonsquare"] for r in sub], dtype=float),
        ])
        y = np.array([r["blob_count"] for r in sub], dtype=float)
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot
        print(f"  real vs {g:12s}: log(resize_ratio) coef={coef[1]:+7.2f}  "
              f"is_nonsquare coef={coef[2]:+7.2f}  R^2={r2:.3f}  n={len(sub)}")


if __name__ == "__main__":
    main()
