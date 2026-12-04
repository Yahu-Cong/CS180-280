# Full Indoor-Image Corner-Structure Experiment

Full inference processed **8,652** image records: 6,072 train images, 1,254 validation images, and 1,326 test images. The experiment used fixed Depth Anything V2 Metric Indoor Small and GeoCalib weights, automatic RGB candidates, and geometric fitting. Data hashes, model caches, and per-image score aggregation all passed the integrity checks.

## Test Metrics

Under the shared evaluation protocol recorded in [`protocol_snapshot.md`](protocol_snapshot.md), each generator's AUROC compares all of that generator's scorable images with all scorable real images in the test split. The pooled AUROC is the arithmetic mean of the five generator AUROCs. The 95% percentile intervals use 1,000 caption-group bootstrap resamples with random seed 180.

| Generator | Scorable generated images | AUROC [95% CI] |
|---|---:|---|
| SD 2.1 | 220 | 0.503 [0.442, 0.556] |
| SDXL | 221 | 0.476 [0.424, 0.529] |
| SD 3 | 221 | 0.436 [0.383, 0.492] |
| DALL·E 3 | 221 | 0.547 [0.493, 0.602] |
| Midjourney v6 | 221 | 0.492 [0.441, 0.544] |
| **Equal-weight mean across five generators** | — | **0.491 [0.450, 0.532]** |

Numerical scores were obtained for 1,325 of 1,326 test images. The missing score belongs to one SD 2.1 image rejected by the quality checks. The CSV retains all 1,326 rows and leaves that score blank. AUROC uses only images with numerical scores, while the coverage counts are reported separately.

## Method and Limitations

RGB candidates were frozen before depth scoring. The per-image score is the median error across all candidate edges that passed the geometric and depth-continuity checks; a higher score predicts a generated image. Edges were not selected by their final error, and the score direction was not reversed. An automatic candidate indicates computational eligibility only; it is not a manually confirmed physical corner.

This run generated and reviewed results for train, validation, and test. No comparison of candidate schemes on validation data was recorded as the basis for selecting the final configuration. The current test metrics were computed from the saved per-image scores under one shared definition. Because the test results were viewed, this is exploratory analysis rather than a one-time confirmation evaluation on an untouched test set. A confirmatory evaluation would require a new independent test set after fixing the method on train and selecting settings on validation.

Thirteen of the 8,652 images have no defined numerical score, so the strict requirement of one numerical value per image is not fully met. Images without a candidate passing the checks cannot receive a reasonable score under the existing geometric definition; no values were imputed. The current workspace implements only wall-corner reprojection. Depth-normal consistency, collinearity across occluders, and texture deformation have no implementation or results here.

Approximately 94% of the data comes from bathrooms and kitchens. The generators are from 2023–24. Original source resolutions range from roughly 270 to 1,024 pixels before all images were standardized to 256×256; some generated images do not perfectly match their captions. The test split contains 221 real images; 15 captions are associated with multiple photo instances. Six groups contain Midjourney content repeated across captions and are handled under the caption-group rules. The depth and camera estimators can also make errors, so the geometric score does not represent ground-truth scene geometry.

Detailed coverage, run parameters, missing-score statuses, and integrity records are in [`full/REPORT_ZH.md`](full/REPORT_ZH.md). Per-image test scores are in [`full/protocol_evaluation/test_scores.csv`](full/protocol_evaluation/test_scores.csv), and machine-readable metrics are in [`full/protocol_evaluation/metrics.json`](full/protocol_evaluation/metrics.json).
