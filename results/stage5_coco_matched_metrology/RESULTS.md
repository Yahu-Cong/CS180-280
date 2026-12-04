# Object-height consistency — results

**The cue does not separate real from generated images, and coverage is
too low to be usable as-is.** Only 15.1% of images have ≥2 floor-standing
reference objects, the minimum needed to compute a dispersion score. On
the held-out test split, the score (`chi2_nu`) gets pooled AUROC **0.448**
— the point estimate is below chance (real photos imply *more* scattered
camera heights than generated images do, backwards from the hypothesis),
but with only 23 scored real images on test the 95% CI straddles 0.5, so
this doesn't reach significance the way it did on the full 8,652-image
pool (0.400, CI excludes 0.5 — see below).

## Test-split results (shared protocol)

AUROC of generated vs. real, `coco_indoor_trainval` test split; 95% CI from
1,000 caption-group bootstrap resamples. Declared direction: higher
dispersion (`chi2_nu`) = predicted generated.

| Generator | n (real / gen) | AUROC [95% CI] |
| --- | ---: | --- |
| DALL·E 3 | 23 / 55 | 0.426 [0.286, 0.578] |
| Midjourney | 23 / 31 | 0.373 [0.218, 0.519] |
| SD 2.1 | 23 / 25 | 0.511 [0.364, 0.672] |
| SD 3 | 23 / 20 | 0.478 [0.326, 0.629] |
| SDXL | 23 / 45 | 0.450 [0.312, 0.599] |
| **Pooled (mean of 5)** | — | **0.448 [0.328, 0.571]** |

Val split agrees: pooled 0.449 [0.320, 0.562]. Only 223 of 1,326 test
images reach the ≥2-object coverage floor at all (see Coverage below) —
these intervals are wide because the scored subset is small, not because
the split is unusual.

## Why the full-dataset result looked stronger (and isn't trustworthy as stated)

Pooling all 8,652 images with no held-out split (the pilot's original
methodology, before the shared protocol existed) gives pooled AUROC
**0.400 [0.357, 0.446]** — a CI that excludes 0.5 and reads as a
significant reversal:

| Generator | AUROC [95% CI] (full dataset, no split) |
| --- | --- |
| DALL·E 3 | 0.386 [0.338, 0.437] |
| Midjourney | 0.343 [0.290, 0.396] |
| SD 2.1 | 0.437 [0.383, 0.493] |
| SD 3 | 0.415 [0.355, 0.473] |
| SDXL | 0.419 [0.369, 0.468] |

**This changes the conclusion in one real way: evaluated under the team's
current held-out-split methodology, the reversal is no longer
statistically significant.** The point estimate is still below 0.5 in both
evaluations, but "significantly reversed" was an artifact of evaluating on
~6× more images than a proper split allows, not a finding that survives
held-out evaluation. Individually, SD2.1 and SD3 aren't even below 0.5 on
the test split.

A caveat that cuts the other way: hyperparameters and two detection-pipeline
bug fixes (below) were chosen by inspecting extreme examples across the
*entire* 8,652-image set, not restricted to train/val — a methodology
violation under the protocol's "every choice on val only" rule. The test
numbers above are correctly split and pooled, but not a fully clean
held-out evaluation in the strictest sense.

## Confound check

Raw floor-standing object count `N` (no geometry at all), full dataset:

| Generator | AUROC (N) |
| --- | ---: |
| DALL·E 3 | 0.624 |
| Midjourney | 0.527 |
| SD 2.1 | 0.528 |
| SD 3 | 0.467 |
| SDXL | 0.591 |
| **Pooled** | **0.547** |

A mild confound (DALL·E 3 and SDXL images tend to have slightly more
detectable floor-standing objects than real photos), but far weaker than
stage4's line-count confound (0.913 on DALL·E 3 alone, 0.622 pooled on the
test split — see [stage4's RESULTS.md](../stage4_coco_matched_collinearity/RESULTS.md))
and weaker than this method's own reversed effect — object count isn't
doing most of the work here; the geometry itself is actively
anti-correlated with the hypothesis.

## Method in brief

YOLOv8s-seg detects floor-standing reference objects (toilets, ovens,
refrigerators, etc.); each object's base/top mask extent plus the camera
intrinsics imply a camera height. In a real photo, every object in the
same image should imply the *same* camera height (one camera, one scene);
`chi2_nu` is the reduced chi-square dispersion of implied heights across
an image's objects — low dispersion = consistent = "real"-looking. Needs
≥2 objects to compute at all. Full spec:
[`PROTOCOL_METROLOGY.md`](../../stage5/PROTOCOL_METROLOGY.md).

## Two real detection-pipeline bugs were found and fixed — and fixing them barely moved the number

Mid-analysis, the lowest-dispersion extremes were dominated by YOLO
detecting the *same physical object twice* (duplicate overlapping boxes),
trivially faking a perfect score. Fixed with IoU-based deduplication, full
rerun. Still reversed (0.393), so before accepting that at face value: two
more bugs were found by inspecting the most extreme remaining real-photo
cases — (a) the IoU dedup still missed duplicates when one YOLO mask leaked
into the background and became ~2× the other's area, and (b) YOLO
occasionally merges a floor-standing object's mask with adjacent background,
landing the "top" point on a wall instead of the object. Both fixed, full
rerun again (the numbers above). **Fixing both bugs moved pooled AUROC from
0.393 to 0.400 — essentially no change, still reversed.** These bugs were
real and worth fixing, but aren't the explanation for the reversal — see
`DEVIATIONS.md` items 8 and 10 for the full investigation.

## Coverage

| Generator | Scored | Total | Coverage |
| --- | ---: | ---: | ---: |
| DALL·E 3 | 310 | 1442 | 21.5% |
| Midjourney | 183 | 1442 | 12.7% |
| Real | 182 | 1442 | 12.6% |
| SD 2.1 | 208 | 1442 | 14.4% |
| SD 3 | 139 | 1442 | 9.6% |
| SDXL | 286 | 1442 | 19.8% |

**15.1% overall (1,308 / 8,652)** — below the spec's own 20% go/no-go bar.
This dataset's indoor captions are bathroom/kitchen-heavy, and most of
those photos have exactly one floor-standing reference object — too few
for a dispersion statistic.

## Examples: how it works and how it fails

**Works — real photo, correctly low dispersion**
(`images/real/c1216_0.jpg`, chi2_nu = 0.00038): four COCO-"toilet"
detections (actually urinals — COCO has no separate class) in a public
restroom, all implying camera heights within 1cm of each other.
![works: real, low score](examples/works_real_low_score.png)

**Works — generated photo, correctly high dispersion**
(`images/sdxl/c0950_0.jpg`, chi2_nu = 101.2): an SDXL kitchen with floor
clutter disrupting the oven's base-point extraction — plausibly a detector
artifact, not evidence the generator "doesn't understand scale."
![works: generated, high score](examples/works_generated_high_score.png)

**Fails — real photo, false positive** (`images/real/c1360_0.jpg`,
chi2_nu = 88.5): a cluttered real bathroom where the toilet's extracted
"top" point reads 1.70m (a real toilet is ~0.75m) — a base/top-extraction
failure, not a camera-geometry failure.
![fails: real, high score](examples/fails_real_high_score.png)

**Fails — generated photo, false negative**
(`images/midjourney/c0239_0.jpg`, chi2_nu ≈ 3×10⁻⁸): Midjourney rendered
two toilets at *exactly* the same implied camera height — nothing
geometrically wrong here for this method to catch.
![fails: generated, low score](examples/fails_generated_low_score.png)

## Limitations

- Coverage (15.1%) is below the spec's own 20% go/no-go threshold —
  this cue can't be evaluated on most of the dataset at all.
- Base/top-point extraction noise (see "Fails" examples above) is a
  plausible driver of the reversal, but two targeted bug fixes barely
  moved the number — the hypothesis needs a systematic audit of
  extraction error against real vs. generated images, not another
  targeted fix, before investing further (e.g. fitted priors or the
  open-vocab door/counter extension in the spec).
- Hyperparameter/bug-fix choices were informed by looking at images across
  the full dataset, not just train/val — see the caveat above.

## Reproduce / supporting files

[Protocol](../../stage5/PROTOCOL_METROLOGY.md) ·
[Deviations from spec, incl. both bug investigations](../../stage5/DEVIATIONS.md) ·
[Re-evaluation script](../../stage5/eval_protocol_metrology.py) ·
[Per-image raw scores](results.jsonl) · [Slide deck](metrology_result.pptx)
