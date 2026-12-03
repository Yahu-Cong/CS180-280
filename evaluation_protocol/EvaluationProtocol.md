# Evaluation protocol (shared by all four tests)

Every test (depth–normal consistency, collinearity across occluders, texture deformation, wall-corner reprojection) is evaluated the same way on the same data, so the numbers can be compared.

## 1. Data and splits
- Data: `dataset/cocoai_indoor_train_val_test/` (MS COCOAI indoor images, train and validation splits of the original dataset only; 256 × 256 JPEG). 1,424 caption groups, 8,652 images.
- A **caption group** is the real photograph plus the five images generated from its caption (SD 2.1, SDXL, SD3, DALL·E 3, Midjourney v6).
- Split rule: `bucket = int(sha1("split_v1|" + caption), 16) mod 100`, with caption lowercased and whitespace collapsed. Buckets 0–69 train, 70–84 val, 85–99 test. The few caption groups linked by byte-identical images are merged (see `SPLITS.md`).

| Split | Caption groups | Real images | Generated images |
|---|---|---|---|
| train | 999 | 1,012 | 5,060 |
| val | 207 | 209 | 1,045 |
| test | 218 | 221 | 1,105 |

- Never place images of one caption group in different splits. Do not use the original dataset's own train/val/test labels.

## 2. Task and score
- Binary task: **generated = positive, real = negative**. Each test outputs one number per image; higher means "more likely generated". If a cue is expected to be lower for generated images, flip the sign **before** looking at test results and say so.
- Tests may be a hand-built score (no training) or a trained model. Either way the rules below apply.

## 3. Use of the splits
| Split | Use |
|---|---|
| train | Fit anything that has parameters (CNN weights, classifier on features, normalization statistics). |
| val | Every choice: hyperparameters, early-stopping epoch, which statistic or mask setting, which input channels, the decision threshold. |
| test | Used once, after all choices are frozen, for the reported numbers. |

- A hand-built score with no fitted parameters still has choices (mask size, top-percentile, sign). Choose them on val only. Earlier scans on small subsets are exploratory and labelled as such.
- Report every variant tried and which one val selected. Never pick by test.

## 4. Metrics
- **AUROC** of generated versus real on the test set.
- **Per generator:** AUROC of that generator's images against all test real images (5 numbers).
- **Pooled:** the mean of the five per-generator AUROCs (not a concatenation of all fakes, which would weight the five classes against the reals differently).
- **Confidence interval:** 95% percentile bootstrap, resampling **caption groups** (not images) with replacement, 1,000 resamples; recompute every metric inside each resample.
- **Operating point (optional):** threshold set on val so that 5% of val real images are flagged; report the true-positive rate and the false-positive rate it gives on test.

## 5. Known caveats to state with the results
- The data are indoor scenes (about 94% bathrooms and kitchens) from generators of 2023–24.
- Some generated images do not match their captions; native resolution differs by source (270–1024 px) before resizing.
- The test set has 221 real images, so intervals are not narrow.
- 15 captions are shared by several photographs, and 6 Midjourney images repeat under different captions; both are handled by the grouping rule.
- The pretrained estimators have their own errors, so a high inconsistency can be an estimator mistake and not an impossible scene.

## 6. What to hand in per test
A table with per-generator AUROC, pooled AUROC and 95% interval on test; the choices made on val; and the per-image test scores as a CSV (`caption_group, source, instance, score`).
