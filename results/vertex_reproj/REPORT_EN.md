# Three-plane vertex reprojection — Extension

This extends two-plane intersection-line reprojection by fitting three surface interiors and projecting their common 3D point. The current coverage revision scores **492/1,326 original test images (37.10%)**, including **68/221 real photographs**. Pooled test AUROC is **0.414 [0.339, 0.490]**. Increased numerical coverage has not established improved detection.

## Data, score, and method

The experiment uses the same 8,652 input records, caption split, image bytes, frozen depth estimates and intrinsics as the two-plane baseline. Generated is positive; higher normalized reprojection error predicts generated. Each generator is compared with all scored test real images; the pooled value equally averages five generators. Intervals use 1,000 caption-group bootstrap resamples, seed 180. Missing image scores remain blank.

1. Detect RGB lines with OpenCV LSD, keep at most 80 lines at least 16 px long, and search for endpoint-supported three-ray Y junctions within 16 px. Perpendicular line-to-junction tolerance remains 3 px and the three sectors span 35°–170°. A line may extend at most 3 px behind its proposed outward ray, preventing small central crossings from masquerading as corners. Rank by RGB line length, suppress candidates within 16 px, and keep at most 12 per image. No depth, labels or final errors enter proposal selection.
2. Use three disjoint annular sectors, outer radius 32 px, excluding the central 8 px and samples within 5 px of any boundary line. Back-project and fit each surface separately. Shorter observed rays can imply extrapolating the sampling boundary beyond the visible segment.
3. Keep the baseline's RANSAC, minimum point/inlier requirements, 8° minimum plane angle, and 0.10 depth-continuity check. The normal matrix condition number must be at most 1e5 and the intersection must be in front of the camera.
4. Solve the three plane equations for the 3D vertex, project through K, and measure distance from the RGB junction divided by image diagonal. The image score is the median over all accepted vertices.

The proposed sectors are not guaranteed to be three physical adjacent surfaces. A fixed sample of 12 scored validation images includes people, curved objects and occlusion boundaries. The review is qualitative, not a semantic precision estimate, and did not change the selected settings.

## Validation selection and coverage revision

The previous detector required 32 px lines and 8 px endpoint proximity. It found no candidates in 1,144/1,254 validation and 1,205/1,326 test images. Enlarging the surface radius from 32 to 48 px reduced validation coverage from 78 to 56, with no additional scored images. The new revision therefore modifies candidate recall while keeping radius and geometry filters fixed.

Before this revision's geometry scoring, the selection rule was fixed: maximize the minimum per-source scored count on validation, then total scored count; break ties with smaller endpoint tolerance and then longer lines. Source sizes are equal. AUROC is reported but does not select the configuration. This differs from the previous radius/AUROC selection rule and explicitly targets coverage.

| Min line / endpoint tolerance (px) | Images with candidates | Scored | Scored real | Minimum per source | AUROC [95% CI] |
|---|---:|---:|---:|---:|---|
| 32 / 8 | 91 | 67 | 7 | 7 | 0.571 [0.257, 0.842] |
| 16 / 8 | 417 | 216 | 27 | 23 | 0.546 [0.414, 0.684] |
| 32 / 16 | 162 | 107 | 12 | 11 | 0.551 [0.340, 0.751] |
| 16 / 16 | 744 | 429 | 59 | 59 | 0.465 [0.382, 0.554] |

Selected **L16_E16**, radius **32 px**, before this revision's train/test processing. All four variants include the new outward-ray check, so 32/8 is not exactly the previous detector.

| Split | Images | Previous scored | Current scored | Current coverage | Previous real | Current real |
|---|---:|---:|---:|---:|---:|---:|
| train | 6072 | 352 | 2279 | 37.53% | 44 | 352 |
| val | 1254 | 78 | 429 | 34.21% | 7 | 59 |
| test | 1326 | 70 | 492 | 37.10% | 5 | 68 |

## Original five-generator test results

| Generator | Scored generated / 221 | AUROC [95% CI] |
|---|---:|---|
| SD 2.1 | 88/221 | 0.421 [0.342, 0.506] |
| SDXL | 93/221 | 0.372 [0.288, 0.459] |
| SD 3 | 95/221 | 0.444 [0.358, 0.531] |
| DALL·E 3 | 62/221 | 0.367 [0.273, 0.464] |
| Midjourney v6 | 86/221 | 0.467 [0.371, 0.558] |

**Pooled AUROC: 0.414 [0.339, 0.490].** On the identical 492 scored images, the two-plane baseline achieves 0.492 [0.419, 0.568]. The paired difference (vertex minus edge) is **-0.078 [-0.176, +0.024]**. The interval includes zero; there is no demonstrated advantage. The previous sparse vertex result was 0.551 [0.300, 0.774] on 70 images, including five real photos; different scored cohorts prevent treating the change as a controlled method comparison.

Current image statuses on test: 510 have no RGB Y junction, 324 have candidates but none pass, and 492 score. Corresponding train counts are 2,379 / 1,414 / 2,279; validation counts are 510 / 315 / 429.

## FLUX.1 [schnell]: unseen-generator test

The supplied dataset has **220 images in 217 original test caption groups**, all 256 × 256 JPEG. The missing generation `c1409_0` is an upstream failure, not a detector failure. Native resolution was 1024 × 1024; generation details are in [generators.md](../../../dataset/flux/generators.md). No parameters, score direction or input preprocessing were changed on FLUX.

| Comparison | Scored real / eligible | Scored FLUX / supplied | AUROC [95% CI] |
|---|---:|---:|---|
| All original test real records | 68/221 | 80/220 | 0.387 [0.295, 0.473] |
| Available caption-instance cohort | 68/220 | 80/220 | 0.387 [0.299, 0.485] |

There are 158 images with RGB candidates: **80 score (36.36%)**, 78 fail geometry checks, and 62 have no candidate. Candidate rejection counts: `{"depth_discontinuity_possible_occlusion": 101, "nearly_parallel_planes": 50, "insufficient_surface_points": 17, "poor_plane_consensus": 28, "vertex_behind_camera": 7}`. The primary evaluation compares all scored real images with all scored FLUX images. The supplementary cohort excludes the real instance with no FLUX generation; it is still all-real-versus-generated AUROC, not pair accuracy. The intervals use 1,000 caption-group resamples, seed 180; all resamples are valid. Primary and supplementary cohorts contain 218 and 217 groups. Missing scores remain blank, and FLUX does not alter the original five-generator pooled AUROC.

The same newly computed Depth Anything V2 Metric Indoor Small / GeoCalib cache is shared with the edge method. Original model weight hashes and inference settings are checked; old real-image scores are reused. Vertex scoring retains OpenCV 5.0.0 / NumPy 2.5.3. No new model is fitted. The declared higher-error-means-generated score is below chance; it was not reversed after seeing the results. Candidate semantics and monocular estimation errors remain unresolved.

Artifacts are consolidated in [experiment.json](experiment.json), [scores.csv](scores.csv) and [artifacts.zip](artifacts.zip); see the storage instructions below.

## Interpretation and earlier attempts

- Original baseline test, sparse prototypes and the previous vertex test have already been inspected. All in-distribution results remain exploratory. The new FLUX run freezes settings and does not make it an independent population-level validation of the physical hypothesis.
- Early prototypes enumerated plane choices from the sides of old edges without guaranteeing three different adjacent surfaces. They scored only six test images with continuity filtering, or 14 without it, each with one real photo and no Midjourney score. Their five-generator pooled AUROC was undefined and the old result directories were removed.
- Earlier 12–96 px endpoint/line-tolerance scans inspected prototype test coverage. They were not independent performance tests. The current revision uses a validation comparison and retains depth-continuity checks.
- Numerical score coverage is not verified physical-vertex recall. The input distribution, surface selection, depth estimator, calibration and plane fitting can all influence the outcome. No common-resolution confound-control experiment was run here.
- Images without an accepted vertex have no defined score. AUROC applies only to the scored subset and cannot be interpreted as performance on all images. Coverage differs by source.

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

