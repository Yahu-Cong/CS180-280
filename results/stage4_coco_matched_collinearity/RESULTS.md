# Collinearity across occluders — results

**The cue does not separate real from generated images.** On the held-out
test split, the geometric score (`mean_score`) gets pooled AUROC **0.504**
— indistinguishable from chance. A trivial non-geometric baseline, raw
line count, gets **0.622** pooled and **0.913** on DALL·E 3 alone: almost
all of the weak separability in this dataset comes from how many straight
edges an edge detector finds, not from whether lines resume collinear
across an occluder.

## Test-split results (shared protocol)

AUROC of generated vs. real, `coco_indoor_trainval` test split (1,314
images, 216 caption groups); 95% CI from 1,000 caption-group bootstrap
resamples. Declared direction: higher score = predicted generated.

| Generator | n (real / gen) | AUROC [95% CI] |
| --- | ---: | --- |
| DALL·E 3 | 218 / 219 | 0.522 [0.469, 0.572] |
| Midjourney | 218 / 219 | 0.507 [0.461, 0.560] |
| SD 2.1 | 218 / 218 | 0.452 [0.404, 0.505] |
| SD 3 | 218 / 219 | 0.507 [0.454, 0.556] |
| SDXL | 218 / 219 | 0.533 [0.482, 0.586] |
| **Pooled (mean of 5)** | — | **0.504 [0.463, 0.543]** |

Val split agrees: pooled 0.517 [0.479, 0.553]. Coverage: 1,312 / 1,314 test
images scored (2 `insufficient_structure`, see Coverage below).

## Why it doesn't work: the line-count confound

The mandatory confound check (`SPEC_COLLINEARITY.md` §6) scores raw edge
count with no geometric reasoning at all, same split and bootstrap:

| Generator | AUROC (num_lines) [95% CI] |
| --- | --- |
| DALL·E 3 | **0.913 [0.888, 0.938]** |
| Midjourney | 0.709 [0.668, 0.749] |
| SD 2.1 | 0.490 [0.454, 0.527] |
| SD 3 | 0.420 [0.386, 0.450] |
| SDXL | 0.579 [0.542, 0.614] |
| **Pooled (mean of 5)** | **0.622 [0.597, 0.646]** |

That is stronger than the geometric score itself on DALL·E 3 (0.913 vs.
0.522) — line count explains the dataset's weak real/fake separability
better than the method's own geometry does. **Root cause, quantified in
[`DATASET_CONFOUNDS.md`](../../DATASET_CONFOUNDS.md):** every image is
saved at 256×256, but native resolution before that resize varies hugely
by source (DALL·E 3 ≈270×270, ~1.05× downsample; Midjourney ≈436×436,
~1.7×; real COCO ≈640×480, ~2×; SD2.1 ≈768×768, ~3×; SDXL/SD3 ≈1024×1024,
~4×). Heavier downsampling blurs away fine texture and kills short edges
before the line detector ever runs; the `num_lines` ranking tracks resize
ratio almost exactly, and restricting to the square-original real photos
only brings DALL·E 3's confound down to 0.826 — smaller, not gone.

## Method in brief

For each image, candidate occluder pairs are found among detected line
segments; for each pair, the line segments on either side of the occluder
are extrapolated and the angular/offset residual between them is measured
(lower residual = more collinear = more "real"-looking). `mean_score`
averages the residual over all candidate pairs in an image. Full spec:
[`PROTOCOL_COLLINEARITY.md`](../../stage4/PROTOCOL_COLLINEARITY.md).

## Coverage

8,645 / 8,652 images overall (99.9%) produced at least one candidate pair;
7 (`{midjourney: 2, real: 1, sd21: 3, sd3: 1}`) were `insufficient_structure`
(fewer than 2 lines detected, or no pair passed the geometric filters) and
excluded from the `mean_score` AUROC — kept in the confound check, which
doesn't require a residual.

## Examples: how it works and how it fails

**Works — real photo, correctly low residual** (`images/real/c0912_0.jpg`,
score 0.242): a bathroom with a toilet tank lid edge interrupted by the
photographer's framing; the two visible pieces resume cleanly collinear.
![works: real, low score](examples/works_real_low_score.png)

**Works — generated photo, correctly high residual**
(`images/sd21/c1128_0.jpg`, score 0.957): SD2.1 bathroom-mirror scene where
the mirror's vertical edge, occluded by a foreground faucet, resumes
noticeably offset above vs. below the occluder.
![works: generated, high score](examples/works_generated_high_score.png)

**Fails — real photo, false positive** (`images/real/c1086_0.jpg`, score
0.781): camera lens distortion bends nominally-straight wall/ceiling edges
in a wide-angle bathroom shot, violating the pinhole-camera assumption.
![fails: real, high score](examples/fails_real_high_score.png)

**Fails — generated photo, false negative** (`images/sd21/c0335_0.jpg`,
score 0.167): SD2.1 generated a plain, regular tiled bathroom — nothing
geometrically wrong for the method to catch.
![fails: generated, low score](examples/fails_generated_low_score.png)

## Limitations

- Pooled AUROC on an illustrative median-split threshold looks good
  (precision 0.838) purely from class imbalance (1 real : 5 generated,
  base rate 0.833 ≈ that precision) — AUROC and balanced accuracy
  (~0.508, chance) are the numbers that matter, not this threshold.
- The pinhole-camera assumption penalizes real photos with ordinary lens
  distortion (see "Fails — real photo" above).
- A generator that happens to produce simple, regular architecture with
  few occlusions trivially passes this test regardless of whether it's
  geometrically consistent elsewhere (see "Fails — generated photo" above).

## Reproduce / supporting files

[Full pre-protocol pilot report](REPORT.md) (8,652-image pool, no held-out
split — superseded by the table above but has the original hyperparameter
sweep and a larger example gallery) · [Protocol](../../stage4/PROTOCOL_COLLINEARITY.md)
· [Confound root-cause writeup](../../DATASET_CONFOUNDS.md) ·
[Re-evaluation script](../../stage4/eval_protocol_collinearity.py) ·
[Per-image raw scores](results.jsonl) · [Slide deck](collinearity_result.pptx)
