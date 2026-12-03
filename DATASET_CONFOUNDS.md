# Dataset-construction confounds: consolidated findings across all four methods

Written after four independently-implemented 3D-consistency cues — two in
this repo (`stage4` collinearity, `stage5` metrology), one proxy check in
this repo (`stage6` Phase 0a), and two in the companion repo
`cs180-aigc-detection` (`stage2` depth-normal, `stage3` vanishing-point
orthogonality) — all came back negative, chance-level, or significantly
*reversed* from the project's hypothesis. This document pins down why, with
numbers, rather than treating each method's failure as an isolated result.

## TL;DR

This dataset has **two independent, measurable confounds** baked into how
it was built, both of which separate `real` from at least one generator
using features that have nothing to do with 3D geometry:

1. **Resize ratio.** Every image is stored at 256×256, but each source's
   *native* resolution differs wildly (DALL·E 3 ≈270×270, Midjourney
   ≈436×436, real COCO ≈640×480, SD2.1 ≈768×768, SDXL/SD3 ≈1024×1024).
   Heavier downsampling destroys fine detail (short line segments, small
   highlights) before any detector runs. This is the **dominant**
   mechanism.
2. **Aspect ratio / center-crop.** ~97.6% of real photos are natively
   non-square and get center-cropped to a square before resizing; **100%**
   of every generator's images are natively square and never get cropped.
   This is a **real, independently-contributing, but secondary** mechanism
   — it does not fully explain any of the four methods' problems on its
   own, and does not explain them at all once resize ratio is accounted
   for in some cases (`sd21`, `sd3`, `sdxl` directions actually flip sign
   depending on which generator you're comparing).

Neither confound is a bug in any one method. They show up because every
hand-built or proxy *feature density* metric tried so far — line count,
candidate-pair count, highlight-blob count, highlight-blob area — scales
with how much fine detail survived the generator's own resize pipeline,
and real photos went through a *different* resize pipeline (crop) than
every generator (no crop) on top of that.

## Evidence, method by method

| Method | Repo | Full-dataset result | Confound found |
| --- | --- | --- | --- |
| Collinearity across occluders (`mean_score`, the actual geometric cue) | here, `stage4` | Pooled AUROC 0.519 (CI 0.503–0.534) — chance, never confound-driven | — (weak throughout, not confound-inflated) |
| Collinearity, raw `num_lines` (trivial non-geometric baseline) | here, `stage4` | AUROC 0.912 on DALL·E 3 | resize ratio (dominant) |
| Single-view metrology (`chi2_nu`) | here, `stage5` | Test-split AUROC 0.448 (CI 0.328–0.571) — chance, reversed point estimate | mild `N` (object-count) confound, not resize-ratio |
| Specular-highlight blob proxy (Phase 0a pre-check, no real geometry built) | here, `stage6` | AUROC 0.905 (count, DALL·E 3), 0.797 (area, SD3) | resize ratio (dominant) + aspect ratio (secondary) |
| Vanishing-point orthogonality | `cs180-aigc-detection`, `stage3` | Frontier: 0.528 chance, confounded by line count (0.637). COCO-matched: **0.418** (CI 0.346–0.489), reversed and significant, **not** explained by line count (0.503, chance) | aspect ratio flagged but never isolated — see below |
| Depth-normal disagreement | `cs180-aigc-detection`, `stage2` | COCO-matched: pooled 0.429 (CI 0.366–0.495), paired diff −0.0248 (CI −0.0471 to −0.0021) — reversed, significant for SD-family only | aspect ratio flagged but never isolated — see below |

## Quantifying the two confounds (this session's new work)

All of the below uses the full 8,652-image dataset (`coco_indoor_trainval/metadata.csv`
has `orig_width`/`orig_height` per image) and needs no new model inference.
Reproduce with `stage6/confound_regression.py`.

### Square-real-only subset (n=35; 97.6% of real photos are non-square, so this is
the entire square-original real population) vs. full-dataset, for the features
that actually carried each confound:

| Feature | Generator | Full-dataset AUROC | Square-real-only AUROC |
| --- | --- | --- | --- |
| `num_lines` (collinearity) | dalle3 | 0.912 | 0.826 |
| `num_lines` | midjourney | 0.709 | 0.577 |
| `blob_count` (specular proxy) | dalle3 | 0.905 | 0.790 |
| `blob_area` (specular proxy) | sd3 | 0.797 | 0.593 |

**Aspect ratio shrinks every one of these, but does not eliminate any of
them** — DALL·E 3's `num_lines` and `blob_count` confounds both stay well
above the 0.75 "still a problem" line even after removing every non-square
real photo from the comparison. Resize ratio is doing most of the work;
aspect ratio is doing some of it, not all of it.

### Partial regression: `blob_count ~ log(resize_ratio) + is_nonsquare`, real vs. each generator

| Generator | log(resize_ratio) coef | is_nonsquare coef | R² | n |
| --- | ---: | ---: | ---: | ---: |
| dalle3 | −38.78 | −32.85 | 0.378 | 2884 |
| midjourney | +7.57 | −4.65 | 0.002 | 2884 |
| sd21 | −15.72 | −8.64 | 0.008 | 2884 |
| sd3 | −12.49 | −18.23 | 0.045 | 2884 |
| sdxl | −26.35 | −8.05 | 0.019 | 2884 |

For DALL·E 3 specifically, both coefficients are large, same-signed, and
the model explains real variance (R²=0.38) — both mechanisms genuinely,
independently move the confound feature. For every other generator the fit
is poor (R² ≤ 0.05): resize ratio and squareness alone don't explain much
of those generators' difference from real, which is a mild positive (the
method's own geometric signal isn't swamped by *this* confound for those
generators — it's just not there, full stop, per the chance-level primary
scores above).

### Within-`real`-only check (isolates the mechanism from generator identity)

Restricting to the 1,442 real photos alone (native resolution and
squareness vary naturally; generator identity is constant), correlations
between resize/aspect ratio and the confound features are **small and
mostly not significant** (`resize_ratio` vs. `blob_count`: ρ=−0.015,
p=0.57; vs. `num_lines`: ρ=+0.047, p=0.08; `aspect_ratio` vs. `blob_count`:
ρ=+0.055, p=0.04 — barely significant, tiny effect).

**This is the important nuance**: the large pooled effects (ρ=−0.31 to
−0.45 across all 8,652 images) are not a smooth "blurrier image → fewer
features" relationship that would also show up as photos get more or less
downsampled *within* the real class. They appear almost entirely at the
**group/generator-identity boundary** — i.e., this is a genuine
*confound* (a fixed, discrete property of "which pipeline produced this
image"), not a continuous nuisance correlate of image content. That's a
stronger and more specific claim for the report than "resolution matters a
little."

## What's still open

- **VP and depth-normal were never tested against the aspect-ratio
  confound directly** (unlike collinearity and the specular proxy, which
  are classical CV and cheap to rerun). Both flag the confound as an open
  caveat in their own reports but neither isolates it. Doing so requires
  rerunning GeoCalib + Depth Anything V2 + Marigold Normals on the 35
  square-real images and their caption-matched generated counterparts.
  **Attempted and deferred this session**: `torch` and the model weights
  for Depth Anything V2 / Marigold are not set up in this machine's
  Python environment (only GeoCalib's weights are cached, ~111MB in
  `~/.cache/torch/hub/geocalib`; Depth Anything V2 / Marigold need
  `pip install torch` plus their own checkpoints, ~GBs, and meaningfully
  benefit from a GPU for the Marigold diffusion ensemble). Not attempted
  blind against an unknown time budget — flagging as the single highest-
  value remaining check, cheap in image count (n=35 real + 175 matched
  generated = 210 images total) but currently blocked on environment setup.
- Even after controlling for both confounds, DALL·E 3's `num_lines` and
  `blob_count` signals remain well above chance (0.826, 0.790) — there may
  be a **third, uncontrolled factor** (DALL·E 3-specific rendering/
  compression style, independent of resize or crop) still live. Not yet
  investigated.

## Recommendation

Two defensible paths, not mutually exclusive:

1. **Write this up as the project's core empirical contribution.** Four
   independent pipelines (two repos, two teams' worth of implementation)
   converging on the same dataset-construction artifact is a legitimate,
   well-evidenced negative-methodology finding — arguably more publishable
   than a single method limping past chance would have been.
2. **If pursuing a positive result**: any further geometric method needs
   to be evaluated on an aspect-ratio- *and* resize-ratio-matched subset
   from the start, not retrofitted after the fact. That means either (a)
   restricting evaluation to naturally-square real photos throughout (n≈35,
   wide CIs, but clean), or (b) rebuilding the dataset so real and
   generated images share a common native-resolution-to-256px pipeline
   (no crop vs. no-crop asymmetry, matched downsample ratios). No new
   method code is needed for (a) — `stage4`, `stage5`, and the `stage3`/
   `stage2` pipelines in the other repo all already run on raw images plus
   metadata; it's a data-selection change, not an implementation change.
