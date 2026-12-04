# Results: collinearity across occluders, COCO-matched pilot

Method: `stage4/collinearity_geometry.py`, hyperparameters frozen in
`stage4/PROTOCOL_COLLINEARITY.md` before this run. Declared direction:
**lower score = predicted real, higher = predicted generated.**

Dataset: the full `coco_indoor_trainval.zip` — 8,652 images, 1,424 caption
groups, 1 real + 5 generators (DALL·E 3, Midjourney, SD2.1, SD3, SDXL) per
caption.

A slide version of this report, with a pipeline-steps figure and a larger
example gallery, is at `collinearity_result.pptx` in this directory.

**Note on evaluation methodology:** everything below through "Recommendation"
predates `evaluation_protocol/EvaluationProtocol.md` (added to `main` after
this pilot) and pools all 8,652 images with no held-out split — the
`results.jsonl`'s own `split` field is the *original COCO* train/validation
label, not a held-out split. See "Re-evaluation under the shared protocol"
near the end for the numbers recomputed the team's current way, on
`stage4/eval_protocol_collinearity.py`'s held-out val/test splits only.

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
hypothesis for several generators (dalle3 AUROC 0.281, midjourney 0.384).
Full numbers in `analysis_output.txt`.

**Illustrative threshold (median split), pooled real vs. any-generated:**
accuracy 0.504, precision 0.838, recall 0.502, F1 0.628, **balanced
accuracy ~0.508** — chance. The precision number is a class-imbalance
artifact (1,441 real vs. 7,204 generated, base rate 0.833, almost exactly
the precision) — AUROC and balanced accuracy are the numbers to trust.

## The mandatory confound check explains why

Per `SPEC_COLLINEARITY.md` §6, raw line/pair counts (no geometric reasoning
at all) were checked against the same labels, over the full dataset:

| Generator | AUROC (num_lines) | AUROC (num_pairs) |
| --- | --- | --- |
| dalle3 | **0.912** | 0.815 |
| midjourney | 0.709 | 0.679 |
| sd21 | 0.488 | 0.500 |
| sd3 | 0.414 | 0.403 |
| sdxl | 0.579 | 0.518 |

Raw line count alone gets AUROC 0.912 on DALL·E 3 — far stronger than the
geometric residual's 0.530 on the same generator. Whatever separability
exists between real and DALL·E 3/Midjourney images in this sample is mostly
explained by how many straight edges LSD detects, not by whether detected
lines actually resume collinear across an occluder.

**Root cause (see `DATASET_CONFOUNDS.md` at the repo root for the full,
quantified cross-method writeup):** every image is saved at 256×256, but
each generator's *native* resolution differs hugely before that resize —
DALL·E 3 ≈270×270 (~1.05× downsample), Midjourney ≈436×436 (~1.7×), real
COCO ≈640×480 (~2×), SD2.1 ≈768×768 (~3×), SDXL/SD3 ≈1024×1024 (~4×).
Heavier downsampling blurs away fine texture and kills short edges before
LSD ever runs. The `num_lines` ranking tracks resize ratio almost exactly.
`DATASET_CONFOUNDS.md` additionally shows the square-real-only subset still
leaves DALL·E 3's `num_lines` confound at AUROC 0.826 (down from 0.912),
and that aspect-ratio/center-crop is a real but secondary contributor on
top of resize ratio.

## Coverage

8,645 / 8,652 images (99.9%) produced at least one candidate pair and got a
real score; 7 images (`{'midjourney': 2, 'real': 1, 'sd21': 3, 'sd3': 1}`)
were `insufficient_structure` and excluded from the residual analysis.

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

## Recommendation

As implemented, this cue is not usable as a standalone real/fake detector on
this dataset — pooled AUROC is within noise of chance, and the confound
check shows most of what little signal exists elsewhere is a resize-ratio
artifact, not geometry.

## Re-evaluation under the shared protocol

`evaluation_protocol/EvaluationProtocol.md` landed on `main` after this
pilot and defines a fixed train/val/test split (caption hashed, 70/15/15)
and a different pooled-AUROC definition (mean of the 5 per-generator
AUROCs, not a concatenated pool). Re-ran `mean_score` (and `num_lines`, the
confound baseline) against both, via `stage4/eval_protocol_collinearity.py`,
**without retuning anything** — hyperparameters were already frozen in
`PROTOCOL_COLLINEARITY.md` before this split existed.

**Split sanity check:** reproducing the protocol's hash rule locally gives
1,001/207/216 train/val/test caption groups against the protocol's own
999/207/218 — val matches exactly, train/test are off by 2 groups each,
the same small discrepancy noted in stage5's re-evaluation (likely the
"byte-identical images merged" caption groups, whose exact list isn't
checked into this repo as `SPLITS.md`). Immaterial at this scale.

**Held-out val split (1,254 images, 207 caption groups):**

| Generator | AUROC (mean_score) | 95% CI | AUROC (num_lines) | 95% CI |
| --- | --- | --- | --- | --- |
| dalle3 | 0.512 | 0.455–0.563 | 0.916 | 0.891–0.938 |
| midjourney | 0.493 | 0.441–0.540 | 0.705 | 0.663–0.744 |
| sd21 | 0.467 | 0.414–0.524 | 0.469 | 0.429–0.507 |
| sd3 | 0.548 | 0.491–0.601 | 0.401 | 0.363–0.440 |
| sdxl | 0.564 | 0.517–0.608 | 0.555 | 0.517–0.597 |
| **pooled (mean of 5)** | **0.517** | **0.479–0.553** | **0.609** | **0.582–0.637** |

**Held-out test split (1,314 images, 216 caption groups):**

| Generator | AUROC (mean_score) | 95% CI | AUROC (num_lines) | 95% CI |
| --- | --- | --- | --- | --- |
| dalle3 | 0.522 | 0.469–0.572 | 0.913 | 0.888–0.938 |
| midjourney | 0.507 | 0.461–0.560 | 0.709 | 0.668–0.749 |
| sd21 | 0.452 | 0.404–0.505 | 0.490 | 0.454–0.527 |
| sd3 | 0.507 | 0.454–0.556 | 0.420 | 0.386–0.450 |
| sdxl | 0.533 | 0.482–0.586 | 0.579 | 0.542–0.614 |
| **pooled (mean of 5)** | **0.504** | **0.463–0.543** | **0.622** | **0.597–0.646** |

**This confirms the full-dataset conclusion survives the stricter held-out
evaluation, on both counts:** the actual geometric score (`mean_score`) is
chance-level on test (0.504, CI straddles 0.5) exactly as it was on the full
8,652-image pool (0.519) — not an artifact of evaluating on 6× more images
than a proper split allows. And the confound is, if anything, slightly
*larger* on the held-out split (pooled `num_lines` AUROC 0.622 on test vs.
the full-dataset's 0.598 mean of the per-generator column above) and
DALL·E 3's `num_lines` confound is essentially unchanged (0.913 vs. 0.912
full-dataset) — this is not a small-sample fluctuation, it's the same
dataset-construction artifact showing up consistently at every split size.
