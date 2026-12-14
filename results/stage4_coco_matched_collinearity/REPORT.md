# Report: collinearity across occluders, COCO-matched pilot

Method: `stage4/collinearity_geometry.py`, hyperparameters frozen in
`stage4/PROTOCOL_COLLINEARITY.md` before this run. Declared direction:
**lower score = predicted real, higher = predicted generated.**

Dataset: the full `coco_indoor_trainval.zip` — 8,652 images, 1,424 caption
groups, 1 real + 5 generators (DALL-E 3, Midjourney, SD2.1, SD3, SDXL) per
caption. Not a subsample; this is larger than the teammate repo's own
300-image COCO-matched pilot.

A slide version of this report, with a pipeline-steps figure and a larger
example gallery (9 images instead of 4: 3 correct classifications, 6
failures spanning different generators and failure mechanisms), is at
`collinearity_result.pptx` in this directory.

## Headline result: the cue does not work on this dataset

**Pooled AUROC (primary, mean aggregate): 0.519 (95% CI 0.503–0.534).** That
is indistinguishable from chance (0.5) once you look at the interval. Per
generator it ranges from 0.475 (SD2.1, i.e. *backwards* — real images score
slightly higher than SD2.1's) up to 0.561 (SDXL, the best case, still weak):

| Generator | AUROC | 95% CI | n groups |
| --- | --- | --- | --- |
| dalle3 | 0.530 | 0.510–0.550 | 1423 |
| midjourney | 0.507 | 0.487–0.526 | 1421 |
| sd21 | 0.475 | 0.455–0.495 | 1420 |
| sd3 | 0.518 | 0.497–0.539 | 1422 |
| sdxl | 0.561 | 0.542–0.581 | 1423 |

Median and best-single-pair aggregates (secondary, reported per spec) are
no better — best-single-pair is actually *anti-correlated* with the
hypothesis for several generators (dalle3 AUROC 0.281, midjourney 0.384),
meaning the single cleanest pair in an image is a worse real/fake signal
than averaging across all of an image's pairs. Full numbers in
`analysis_output.txt`.

**Illustrative threshold (median split), pooled real vs. any-generated:**
accuracy 0.504, precision 0.838, recall 0.502, F1 0.628. The precision
number looks good in isolation but is an artifact of class imbalance (the
pooled set is 1,441 real vs. 7,204 generated — 5 generators to 1 real class
— so a classifier that mostly predicts "generated" gets high precision for
free; the base rate is 0.833, almost exactly matching the precision here).
Balanced accuracy is ~0.508 — chance. **AUROC, not this threshold table, is
the number to trust** — this is exactly why the spec and the reference
paper both use AUROC as primary.

## The mandatory confound check explains why

Per `SPEC_COLLINEARITY.md` §6, raw line/pair counts (with no geometric
reasoning at all) were checked against the same labels:

| Generator | AUROC (num_lines) | AUROC (num_pairs) |
| --- | --- | --- |
| dalle3 | **0.912** | 0.815 |
| midjourney | 0.709 | 0.679 |
| sd21 | 0.488 | 0.500 |
| sd3 | 0.414 | 0.403 |
| sdxl | 0.579 | 0.518 |

Raw line count alone gets AUROC 0.912 on DALL-E 3 — far stronger than the
geometric residual's 0.530 on the same generator. **Whatever separability
exists between real and DALL-E 3/Midjourney images in this sample is mostly
explained by how many straight edges LSD detects (a scene-complexity/style
artifact of those generators), not by whether detected lines actually
resume collinear across an occluder.** The geometric test itself adds
little to nothing beyond that confound. This matches what the literature
check predicted: Sarkar et al. (CVPR 2024) found a learned classifier on
segment counts/length/orientation alone gets AUC 0.58–0.75 without any
geometric reasoning — our confound numbers are consistent with, and in
DALL-E 3's case stronger than, that baseline.

**A follow-up check identified a specific, previously undocumented
mechanism behind this confound: the dataset's resize ratio to the final
256x256 varies hugely by generator, and that alone predicts most of the
line-count ranking.** Every image is saved at 256x256, but each generator's
*native* resolution is different — DALL-E 3 is 270x270 (~1.05x downsample,
barely touched), Midjourney 436x436 (~1.7x), real COCO photos ~640x480
(~2x), SD2.1 768x768 (~3x), SDXL/SD3 1024x1024 (~4x). Heavier downsampling
blurs away fine texture and kills short edges before LSD ever runs on the
image. Pulling median `num_lines` straight from `results.jsonl` by
generator:

| Generator | median num_lines | resize ratio to 256px |
| --- | --- | --- |
| dalle3 | 353 | ~1.05x |
| midjourney | 250 | ~1.7x |
| sdxl | 207 | ~4x |
| real | 187 | ~2x |
| sd21 | 183 | ~3x |
| sd3 | 160 | ~4x |

The ranking tracks resize ratio almost exactly, not generator "style" —
DALL-E 3 and Midjourney, the two generators driving the line-count
confound, are precisely the two least-downsampled sources. This means the
confound is at least partly a dataset-construction artifact sitting
*upstream* of any geometry, not evidence that these generators draw
unrealistic scenes. It also means the v2 object-aware occluder filter
proposed below wouldn't fix it — that filter only touches which pairs get
scored, not how many raw edges a blurrier-or-sharper resize leaves for LSD
to find in the first place. Does not change the headline conclusion (the
method was already near chance before this check); recorded here because
it sharpens the "why," found via a worktree checkout of this branch during
the stage5 session on 2026-11-19, not by rerunning anything.

## Coverage

8,645 / 8,652 images (99.9%) produced at least one candidate pair and got a
real score; 7 images (`{'midjourney': 2, 'real': 1, 'sd21': 3, 'sd3': 1}`)
were `insufficient_structure` (fewer than 2 lines detected, or no pair
passed the geometric filters) and excluded from the residual analysis, per
spec §6's missing-score handling — but kept in the confound-check counts,
which don't require a residual.

## Examples: how it works and how it fails

All four images below are genuine extremes from the full run (lowest/highest
`mean_score` in their class), not cherry-picked for a clean story — given
the pooled AUROC is near chance, these are *illustrative of the geometric
logic*, not representative of typical-case performance.

**Works — real photo, correctly low residual** (`images/real/c0912_0.jpg`,
score 0.242): a bathroom with a toilet tank lid edge interrupted by the
photographer's framing; the two visible pieces resume cleanly collinear,
exactly the geometric signature the method is designed to detect.
![works: real, low score](examples/works_real_low_score.png)

**Works — generated photo, correctly high residual**
(`images/sd21/c1128_0.jpg`, score 0.957): SD2.1 bathroom-mirror scene. The
mirror's vertical edge, occluded by the faucet in the foreground, resumes
noticeably offset above vs. below the occluder — the generator didn't track
the hidden geometry behind the faucet it painted in, which is precisely the
failure mode the method is built to catch.
![works: generated, high score](examples/works_generated_high_score.png)

**Fails — real photo, false positive** (`images/real/c1086_0.jpg`, score
0.781): a real toilet photo where the wall/ceiling edges on the right
register as a bad collinear match. Most likely camera lens distortion
(wide-angle bathroom shots bend nominally-straight edges slightly) — the
pinhole-camera assumption behind this whole method doesn't hold exactly for
real cameras, and this is a real photo being penalized for that.
![fails: real, high score](examples/fails_real_high_score.png)

**Fails — generated photo, false negative** (`images/sd21/c0335_0.jpg`,
score 0.167): SD2.1 generated a plain, regular tiled bathroom with clean
rectilinear wall/floor edges. There's nothing geometrically wrong to catch
here — a generator that happens to produce simple, regular architecture
with few occlusions trivially passes this test.
![fails: generated, low score](examples/fails_generated_low_score.png)

## Recommendation

As implemented, this cue is not usable as a standalone real/fake detector on
this dataset — pooled AUROC is within noise of chance, and the confound
check shows most of what little signal exists elsewhere is a line-count
artifact, not geometry. Per the spec's own §8 contingency: worth discussing
with the team whether to (a) try the v2 object-aware occluder filter
(spec §2's out-of-scope-for-v1 extension, which might reject the kind of
coincidental-but-irrelevant collinear pairs likely inflating noise here), or
(b) pivot this method slot to single-view-metrology or specular-highlight
instead, rather than investing further in this v1 approach.
