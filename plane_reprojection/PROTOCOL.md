# Frozen pilot protocol

This is the historical 48-image pilot protocol. The current `dataset/` input,
fixed train/val/test splits, byte-preserving preparation, and multi-instance
caption aggregation are documented in `README.md`; the historical sampling
rule below does not apply to that curated subset.

Declared after the 11 synthetic geometry tests passed, before RGB annotation,
real-image inference, or inspection of real-image scores (2026-11-19).

- Sample 8 complete indoor caption groups, uniformly without replacement, seed 180,
  from train/validation. One stable row per source; do not use test variants.
  Indoor regex: kitchen, bathroom, bedroom, living room, dining room, office, hallway.
- Center crop to 256 x 256 and JPEG quality 95 for all sources. Geometry and camera
  calibration use that exact image; no intrinsics from the uncropped image are reused.
- Source-blind contact sheets and IDs; annotate from RGB before seeing any depth or scores.
  Prefer the longest clear structural junction with adequate surface interiors.
  Record ineligible images and reasons. Patterns, curves, occlusion contours and
  thin surfaces without enough interior area do not count. Annotation is agent-assisted.
- Frozen Depth Anything V2 Metric Indoor Small (HF revision
  8078d68a9c75a972131914f6afd0c1723be0da7f), plus GeoCalib pinhole v1.0.
  No model is fine-tuned. Run on CPU. Cache optical-axis depth and K at 256 x 256.
- RANSAC: seed 180 (+ surface index); 256 iterations; at most 2,000 points per face;
  at least 80 points and 60% inliers; distance threshold 0.015 times median depth.
  Reject nearly parallel planes (unoriented angle <8 degrees) and degenerate projections.
  Exclude points within 5 pixels of the annotated infinite edge line.
- Sample 101 points uniformly along each observed segment. Primary edge score:
  median perpendicular distance / image diagonal. Primary image score: median of
  valid edge scores. Higher scores predict generated images; never reverse that sign.
- Retain missing scores explicitly. Report annotation and final scoring coverage per source.
  Compare each generator only on captions where both it and the real image are scored.
  Report AUROC and 2,000 caption-group bootstrap replicates, seed 180.
- Same-image artifact control: log(1 + 1000 * mean squared grayscale Laplacian),
  with higher sharpness predicting generated images; no tuning. This is a simple
  image-only control, not a trained detector or replacement for a stronger baseline.
- Diagnostic sensitivity, separate from the primary result: multiply focal lengths
  by 0.8 and 1.2 while holding depth fixed. Do not select the best result.
- This small pilot tests feasibility. No learned fusion or held-out-generator
  improvement is claimed without an independent depth–normal score table and
  a larger caption-disjoint evaluation sample.
