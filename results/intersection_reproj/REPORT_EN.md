# Two-plane intersection-line reprojection

This report consolidates the former project-level experiment report and the detailed split report. **Pooled test AUROC is 0.491 [0.450, 0.532]**, with 1,325 of 1,326 test images scored. The geometric score does not provide reliable separation on this indoor dataset. Results are exploratory because the original train/validation/test results were inspected without a recorded validation selection process.

## Data and shared evaluation

The fixed MS COCOAI indoor dataset contains 8,652 image records, 1,424 caption groups and six sources: real COCO photographs plus SD 2.1, SDXL, SD 3, DALL·E 3 and Midjourney v6. Inputs are 256 × 256 JPEGs. Caption groups remain within one split: 999 train, 207 validation, 218 test. The local root is `dataset/`, corresponding to the protocol's `dataset/cocoai_indoor_train_val_test/`.

Generated is positive. Each generator is compared against **all scored test real images**. Pooled AUROC is the arithmetic mean of five per-generator AUROCs. Intervals are 95% percentile caption-group bootstrap intervals, 1,000 draws, seed 180. Missing scores are never imputed; coverage always includes the failures. See [shared protocol](../../../evaluation_protocol.md).

## Method

1. OpenCV LSD proposes RGB lines at least 32 px long; at most 12 distinct candidates survive RGB-length ranking and duplicate suppression. Trim 10% from either end and sample strips 6–18 px to each side. The candidates are frozen before depth scoring and do not use source labels.
2. Frozen Depth Anything V2 Metric Indoor Small predicts optical-axis metric depth. GeoCalib estimates pinhole intrinsics. Interior samples are back-projected into 3D.
3. Fit each plane with 256 RANSAC trials, at most 2,000 points, at least 80 inliers, at least 60% inlier fraction, and a 0.015 × median-depth distance threshold. Refit with SVD. Require at least an 8° angle between planes and relative depth discontinuity no greater than 0.10.
4. Intersect the planes and project their 3D intersection line. Score its distance from the observed RGB edge, divided by image diagonal. Each image gets the median over accepted candidates. Higher always predicts generated; there is no error-based candidate selection or post-test sign reversal.

These are automatically proposed planar edges, including possible cabinet seams and object contours; they are not manually verified wall corners. Fitting uses surface interiors with a boundary exclusion band and does not optimize the planes or camera to match the observed edge.

## Coverage and original test performance

| Split | Images | Scored | Coverage |
|---|---:|---:|---:|
| train | 6072 | 6061 | 99.82% |
| val | 1254 | 1253 | 99.92% |
| test | 1326 | 1325 | 99.92% |

There are 13 missing scores among 8,652 records. The one missing test score belongs to an SD 2.1 image. All 1,326 test records remain in the CSV; score is blank for the rejected image. All 221 test photographs score.

| Generator | Scored generated | AUROC [95% CI] |
|---|---:|---|
| SD 2.1 | 220 | 0.503 [0.442, 0.556] |
| SDXL | 221 | 0.476 [0.424, 0.529] |
| SD 3 | 221 | 0.436 [0.383, 0.492] |
| DALL·E 3 | 221 | 0.547 [0.493, 0.602] |
| Midjourney v6 | 221 | 0.492 [0.441, 0.544] |

**Five-generator pooled AUROC: 0.491 [0.450, 0.532].**

### train: source-level coverage

| Source | Total | RGB eligible | Scored | Coverage |
|---|---:|---:|---:|---:|
| real | 1012 | 1012 | 1012 | 100.00% |
| sd21 | 1012 | 1010 | 1008 | 99.60% |
| sdxl | 1012 | 1012 | 1010 | 99.80% |
| sd3 | 1012 | 1012 | 1012 | 100.00% |
| dalle3 | 1012 | 1012 | 1011 | 99.90% |
| midjourney6 | 1012 | 1010 | 1008 | 99.60% |

Candidate rejections: `{"nearly_parallel_planes": 13090, "depth_discontinuity_possible_occlusion": 8920, "poor_plane_consensus": 442, "collinear_surface_samples": 3}`.

### val: source-level coverage

| Source | Total | RGB eligible | Scored | Coverage |
|---|---:|---:|---:|---:|
| real | 209 | 209 | 209 | 100.00% |
| sd21 | 209 | 209 | 209 | 100.00% |
| sdxl | 209 | 209 | 209 | 100.00% |
| sd3 | 209 | 209 | 209 | 100.00% |
| dalle3 | 209 | 209 | 209 | 100.00% |
| midjourney6 | 209 | 209 | 208 | 99.52% |

Candidate rejections: `{"nearly_parallel_planes": 2759, "depth_discontinuity_possible_occlusion": 1809, "poor_plane_consensus": 93}`.

### test: source-level coverage

| Source | Total | RGB eligible | Scored | Coverage |
|---|---:|---:|---:|---:|
| real | 221 | 221 | 221 | 100.00% |
| sd21 | 221 | 221 | 220 | 99.55% |
| sdxl | 221 | 221 | 221 | 100.00% |
| sd3 | 221 | 221 | 221 | 100.00% |
| dalle3 | 221 | 221 | 221 | 100.00% |
| midjourney6 | 221 | 221 | 221 | 100.00% |

Candidate rejections: `{"nearly_parallel_planes": 3055, "depth_discontinuity_possible_occlusion": 1927, "poor_plane_consensus": 110, "collinear_surface_samples": 1}`.

## FLUX.1 [schnell]: unseen-generator test

The supplied handoff contains **220 images from 217 original test caption groups**, all 256 × 256 JPEGs. Generation of `c1409_0` failed upstream; this is not a detector failure. The images were generated on 2026-12-06, natively at 1024 × 1024, then processed to the shared input size. No new resizing, score-direction change, fitting, or hyperparameter selection was performed on FLUX. Provenance is in [generators.md](../../../dataset/flux/generators.md).

The primary comparison keeps all 221 original test real records, using only those with defined scores. A supplementary comparison excludes real instance `c1409_0` to match the 220 available generation instances used by the team's remote FLUX table. Both compute ordinary all-real-versus-FLUX AUROC, not within-pair accuracy. Missing detector scores stay blank. The original five-generator pooled metric is unchanged.

| Comparison | Scored real / eligible | Scored FLUX / supplied | AUROC [95% CI] |
|---|---:|---:|---|
| All original test real records | 221/221 | 219/220 | 0.503 [0.450, 0.557] |
| Available caption-instance cohort | 220/220 | 219/220 | 0.504 [0.453, 0.557] |

FLUX numerical coverage is **99.55%**. Image statuses: `{"ok": 219, "quality_rejected": 1}`. Candidate rejection counts: `{"nearly_parallel_planes": 492, "depth_discontinuity_possible_occlusion": 362, "poor_plane_consensus": 30}`. The intervals use 1,000 caption-group resamples, seed 180; all 1,000 resamples were valid in each comparison. The cohorts have 218 and 217 groups respectively, explaining why their intervals can differ even when their point estimates agree.

The two methods share one depth/intrinsics cache generated with the same local Depth Anything V2 Metric Indoor Small and GeoCalib weights as the original run. Weight hashes, image hashes and cache fingerprints were checked. Edge candidate detection/scoring uses OpenCV 5.1.0 and NumPy 2.5.5; vertex detection/scoring uses OpenCV 5.0.0 and NumPy 2.5.3, matching each method's prior scoring environment. FLUX inference uses the original CUDA PyTorch build and Transformers 4.57.3. Real-image scores were reused byte-for-byte.

The edge score remains near chance on this unseen generator.

The team's remote results already include a separate wall-corner FLUX run (AUROC 0.5057, 218 scored generated images, 220 real images). The current local rerun gives 0.504 [0.453, 0.557] on the available-instance cohort, with 219 scored generated images. The results are kept distinct; the remote table does not supply enough intermediate artifacts to establish the cause of the small discrepancy.

Artifacts are consolidated in [experiment.json](experiment.json), [scores.csv](scores.csv) and [artifacts.zip](artifacts.zip); see the storage instructions below.

## Limits and protocol deviations

- The original run inspected all three splits and did not record validation-based configuration selection. Forty-eight training images were used for development and visual review. The saved-score reevaluation is exploratory; re-running the same test cannot restore independence.
- Strict one-numeric-score-per-image coverage is not achieved. All failures remain in coverage denominators, but AUROC uses the scored subset. No optional threshold operating point is reported.
- Numerical coverage does not imply valid physical corners. Reflections, cabinet seams, curved objects and occlusion contours can pass heuristic checks. Greater coverage reflects broader structure proposals as well as automation.
- About 94% of scenes are bathrooms/kitchens. Original generator images span approximately 270–1,024 px before the shared resize. Real images are mostly non-square and cropped. Preprocessing differences and mismatched captions can confound comparisons.
- Fifteen captions correspond to multiple real-photo instances; six groups of repeated Midjourney content are handled by caption grouping. In-split duplicates are retained as dataset records, with no identical-image leakage across splits. Test has only 221 real images.
- Depth and calibration errors contribute to the score. High error is not proof of physically impossible geometry, and the method is not a direct measurement of true scene geometry.

## Reproduction and artifacts

- [experiment.json](experiment.json): consolidated metrics, coverage, frozen settings, model provenance, validation and historical summaries. `documents` uses the original JSON filenames as keys. Recorded code/report hashes describe the historical runs.
- [scores.csv](scores.csv): one table with **8,872 rows** (8,652 original train/val/test records plus 220 FLUX records). `cohort` is `original` or `flux`; `split` preserves the source split. Missing scores remain blank.
- [artifacts.zip](artifacts.zip): lossless image-level fit details, RGB candidates, manifests, original evaluation CSVs, logs and diagnostic overlays. Exact duplicates share one entry through `aliases` in `experiment.json`.
- `figures/`: directly viewable summary plots and contact sheets. All four vertex validation configurations and the previous-run summary remain available in the consolidated metadata and archive.
- [Shared depth cache](../intersection_reproj/depth/): `train.zip`, `val.zip`, `test.zip` and `flux.zip`. NPZ arrays already use lossless compression; precision, original bytes and every score are unchanged.

For the primary FLUX cohort, select `cohort=original, split=test, source=real` plus all `cohort=flux` rows. For the available-instance cohort, additionally exclude real `caption_group=c1409, instance=0`. The original 441/440/220-row exports are retained in the archive.

Restore the expanded layout to a separate directory before running the original experiment commands, from `CS180-280/`:

```bash
python -m plane_reproj.result_archive verify
python -m plane_reproj.result_archive restore --output results_expanded --include-depth
```

Point FLUX commands to `--edge results_expanded/intersection_reproj --vertex results_expanded/vertex_reproj`; vertex commands to `--primary results_expanded/intersection_reproj --output results_expanded/vertex_reproj`; and edge commands to `--output results_expanded/intersection_reproj`. Omitting `--include-depth` restores records and settings only, sufficient for saved-score analysis. The bilingual-report and presentation builders read the compact layout directly.

