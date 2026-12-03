# Results: object-height consistency, COCO-matched pilot

Method: `stage5/ohc/`, hyperparameters frozen in `stage5/PROTOCOL_METROLOGY.md`
before this run. Spec deviations (including three detection-pipeline
correctness bugs found and fixed mid-pass) are in `stage5/DEVIATIONS.md`.
Declared direction:
**higher dispersion (chi2_nu) = predicted generated, lower = predicted real.**

Dataset: the same full `coco_indoor_trainval.zip` used for the collinearity
pilot — 8,652 images, 1,424 caption groups, 1 real + 5 generators (DALL·E 3,
Midjourney, SD2.1, SD3, SDXL) per caption.

A slide version of this report, with the pipeline figure and the example
gallery below, is at `metrology_result.pptx` in this directory.

**Note on evaluation methodology:** everything below through "Recommendation"
predates `evaluation_protocol/EvaluationProtocol.md` (added to `main` after
this pilot) and pools all 8,652 images with no held-out split. See
"Re-evaluation under the shared protocol" near the end for the numbers
recomputed the team's current way, on a held-out test split only.

## Headline result: coverage is low, and the effect is reversed

**Coverage: 1,308 / 8,652 images (15.1%)** reached the `N >= 2` valid
floor-standing-object minimum needed to compute a dispersion score at all —
below the spec's own 20% go/no-go bar (Sec 9). Per generator:

| Generator | Scored | Total | Coverage |
| --- | --- | --- | --- |
| dalle3 | 310 | 1442 | 21.5% |
| midjourney | 183 | 1442 | 12.7% |
| real | 182 | 1442 | 12.6% |
| sd21 | 208 | 1442 | 14.4% |
| sd3 | 139 | 1442 | 9.6% |
| sdxl | 286 | 1442 | 19.8% |

This matches the "honest scope note" in the spec itself: this dataset's
indoor captions are bathroom/kitchen-heavy, and most of those photos have
exactly one floor-standing reference object (one toilet, one oven) — too
few for a dispersion statistic. `person` was essentially never available as
the gauge-fixing anchor Sec 4.2 calls for.

**On the subset that does produce a score, the primary metric (chi2_nu,
the reduced chi-square dispersion across objects) is significantly *below*
chance, in the direction opposite the pre-registered hypothesis:**

**Pooled AUROC: 0.400 (95% CI 0.357–0.446).** Real photos' floor-standing
objects imply *more* scattered camera heights than generated images' do —
the reverse of "a generator can't keep its object scales consistent with
one camera." Every generator individually falls on the same side of 0.5:

| Generator | AUROC | 95% CI | n scored |
| --- | --- | --- | --- |
| dalle3 | 0.386 | 0.338–0.437 | 492 |
| midjourney | 0.343 | 0.290–0.396 | 365 |
| sd21 | 0.437 | 0.383–0.493 | 390 |
| sd3 | 0.415 | 0.355–0.473 | 321 |
| sdxl | 0.419 | 0.369–0.468 | 468 |

Secondary aggregates agree: `chi2_nu_robust` (median-based) pooled AUROC
0.396 (CI 0.354–0.442); `max_pairwise_discrepancy` pooled AUROC 0.414 (CI
0.370–0.459). `same_class_dispersion` is reported in `results.jsonl` but is
rarely computable (needs 2+ objects of the *same* class) and isn't used
here. This consistent, CI-excludes-0.5 reversal is exactly the kind of
result Sec 7 asked us to pre-register a direction for, given "the reversal
history" — and it reversed again, on a different geometric cue than the
ones that reversed before.

**Illustrative threshold (median split), pooled real vs. any-generated:**
accuracy 0.469, precision 0.830, recall 0.482, F1 0.610, **balanced
accuracy 0.436** — below the 0.5 chance line, consistent with the AUROC.
The high precision number is again a base-rate artifact (this scored
subset is 1,126 generated to 182 real, base rate 0.861, almost exactly the
precision) — balanced accuracy and AUROC are the numbers to trust.

## Real correctness bugs were found and fixed — and fixing them barely moved the number

Mid-analysis, the lowest-dispersion extremes were dominated by images where
YOLOv8s-seg had detected the *same physical object twice* (two overlapping,
unmerged boxes for one toilet) — two "objects" that are actually one
trivially agree on implied camera height, faking a perfect real-looking
score. Fixed with an IoU-based same-class deduplication step
(`ohc/contact.py::deduplicate_same_class`) before any scoring, and the full
8,652-image run was redone from scratch. Full details in `DEVIATIONS.md`
item 8.

That rerun still reversed (pooled AUROC 0.393), so rather than accept the
reversal at face value, I inspected the most extreme remaining real-photo
cases qualitatively — all `chi2_nu` 15–24, `classes=['toilet']`, `N=2` —
before looking at what fixing anything would do to the AUROC. Found two
more bugs, both biased toward inflating *real* photos' apparent dispersion
specifically: (a) item 8's IoU dedup still missed same-object duplicates
when one YOLO mask leaked into the background and became ~2x the other's
area, since their symmetric IoU then fell under the 0.5 threshold even
though one mask was ~99–100% contained in the other; and (b) YOLOv8s-seg
occasionally merges a floor-standing object's mask with adjacent
background (confirmed: one connected component, no gap, spanning 80–97% of
image height), landing the "top" point on a wall instead of the object.
Sampled 20 real + 20 generated images with exactly two `toilet` detections:
15% (6/41) of real masks exceeded 80% of image height vs. 0% (0/47) of
generated masks — a real, asymmetric source of extraction noise favoring
real photos. Both are fixed in `ohc/contact.py` (an `iomin`-based dedup
check and a `max_mask_height_frac=0.8` sanity filter) and the full run was
redone again from scratch; the numbers above are from that corrected run.
Full details in `DEVIATIONS.md` item 10.

**Fixing both bugs moved pooled AUROC from 0.393 to 0.400 — essentially no
change, and still significantly reversed.** These two bugs were real and
worth fixing on their own terms, but they are not the explanation for the
reversal: whatever is driving it is broader than these two specific
failure modes. That raises the evidentiary bar for the "extraction noise"
hypothesis in the Recommendation section below — it would need to be a
more pervasive effect than these two bugs account for, not a one-off fix.

## Confound check

Per the same methodology as the collinearity pilot: raw floor-standing
object count `N` (no geometry at all) against the label:

| Generator | AUROC (N) |
| --- | --- |
| dalle3 | 0.624 |
| midjourney | 0.527 |
| sd21 | 0.528 |
| sd3 | 0.467 |
| sdxl | 0.591 |
| **pooled** | **0.547** |

There is a mild confound — DALL·E 3 and SDXL images tend to have slightly
more detectable floor-standing objects than real photos — but it's far
weaker than the collinearity pilot's line-count confound (0.912 on
DALL·E 3) and weaker than the geometric score's own reversed effect. Object
count isn't doing most of the work here; the geometry itself is actively
anti-correlated with the hypothesis.

## Examples: how it works and how it fails

All four are genuine extremes from the scored subset, not cherry-picked for
a clean story — given the pooled AUROC is *below* chance, these illustrate
the geometric logic working as designed in isolated cases, not typical-case
performance.

**Works — real photo, correctly low dispersion**
(`images/real/c1216_0.jpg`, chi2_nu = 0.00038): a row of four COCO-"toilet"
detections (these are actually urinals — COCO's label set has no separate
class for them) in a public restroom. All four imply camera heights within
a centimeter of each other (0.71–0.73 m) — exactly the geometric signature
the method is designed to catch, genuinely one camera, one height, several
standardized fixtures.
![works: real, low score](examples/works_real_low_score.png)

**Works — generated photo, correctly high dispersion**
(`images/sdxl/c0950_0.jpg`, chi2_nu = 101.2): an SDXL kitchen with torn
paper debris scattered on the floor (a common SDXL clutter artifact). The
oven and refrigerator implied wildly different camera heights (max
pairwise discrepancy 7.76 sigma) — plausibly because the floor clutter
disrupts the base-point extraction for the oven, not necessarily because
the generator "doesn't understand scale." A real caveat for this example:
the method can't distinguish "the generator is geometrically inconsistent"
from "a messy real-looking floor fooled the object detector's base point."
![works: generated, high score](examples/works_generated_high_score.png)

**Fails — real photo, false positive**
(`images/real/c1360_0.jpg`, chi2_nu = 88.5): a real bathroom with a toilet
and a person. The toilet's extracted "top" point reads 1.70 m — a real
toilet is about 0.75 m — almost certainly because the base/top extraction
in this cluttered scene (flowers, a dresser, hanging towels beside the
toilet) locked onto the wrong mask extent. This is a base/top-extraction
failure, not a camera-geometry failure, and it's the single largest
contributor to this image's residual.
![fails: real, high score](examples/fails_real_high_score.png)

**Fails — generated photo, false negative**
(`images/midjourney/c0239_0.jpg`, chi2_nu ≈ 3×10⁻⁸): Midjourney rendered
a dilapidated two-toilet bathroom (peeling tile, debris) where both toilets
land at *exactly* 0.73 m implied camera height. The generator got the
relative scale between the two fixtures essentially perfect — there's
nothing geometrically wrong here for this method to catch, even though a
human would clearly spot the scene as AI-generated from the texture and
architecture, not the geometry.
![fails: generated, low score](examples/fails_generated_low_score.png)

## Recommendation

As implemented, this cue doesn't just fail to separate real from
generated — on the ~15% of images where it produces a score at all, it's
significantly anti-correlated with the hypothesis, consistently across all
five generators. Combined with coverage below the spec's own go/no-go
threshold, I'd recommend against investing further in this v1 approach
before investigating *why* the direction reversed. The two detection-
pipeline bugs found and fixed above are real but, per that section, don't
explain it — fixing them moved pooled AUROC by 0.007, not toward 0.5 in any
meaningful way. The two "fails" examples above still point at base/top-point
extraction noise as a plausible broader driver (the toilet example's "top"
point reads a physically impossible 1.70 m for a fixture that's ~0.75 m
tall, and that's with both known bugs already fixed), but given two
targeted fixes barely moved the number, that hypothesis now needs to be
checked systematically — e.g. auditing `base_and_top`'s extraction error
directly against real vs. generated images — rather than assumed. Worth
doing before trying this method's Sec 4.2 (fitted priors) or the
open-vocab door/counter extension: neither fixes a reversed sign driven by
extraction noise rather than by real vs. generated scale consistency.

## Re-evaluation under the shared protocol

`evaluation_protocol/EvaluationProtocol.md` landed on `main` after this
pilot and defines a fixed train/val/test split (caption hashed, 70/15/15)
and a different pooled-AUROC definition (mean of the 5 per-generator
AUROCs, not a concatenated pool of all generated images against all real
images). Re-ran `chi2_nu` against both, via `stage5/eval_protocol_metrology.py`,
**without retuning anything** — the hyperparameters above were already
frozen in `PROTOCOL_METROLOGY.md` before this split existed.

**Split sanity check:** the protocol's own table reports 999/207/218
caption groups (train/val/test); reproducing its hash rule locally gives
1,001/207/216. Val matches exactly; train/test are off by 2 groups each,
most likely the "few caption groups linked by byte-identical images" the
protocol says are merged via a `SPLITS.md` that doesn't exist in this repo
yet. Immaterial at this scale (2 of 1,424 groups) but noted for honesty.

**Held-out test split (223 real-eligible images, 216 caption groups):**

| Generator | AUROC | 95% CI | n_real | n_gen |
| --- | --- | --- | --- | --- |
| dalle3 | 0.426 | 0.286–0.578 | 23 | 55 |
| midjourney | 0.373 | 0.218–0.519 | 23 | 31 |
| sd21 | 0.511 | 0.364–0.672 | 23 | 25 |
| sd3 | 0.478 | 0.326–0.629 | 23 | 20 |
| sdxl | 0.450 | 0.312–0.599 | 23 | 45 |
| **pooled (mean of 5)** | **0.448** | **0.328–0.571** | | |

Val gives essentially the same picture: pooled 0.449 (CI 0.320–0.562).

**This changes the conclusion in one real way: the reversal is no longer
statistically significant.** The point estimate is still below 0.5 (same
direction as the full-dataset result), but with only 23 scored real images
on test, the 95% CI now straddles 0.5 (0.328–0.571) — unlike the
full-dataset pooled-by-concatenation CI (0.357–0.446), which excluded it.
Individually, `sd21` and `sd3` are no longer even below 0.5 on this split.
Nothing here suggests the cue works — it's consistent with chance, not with
the declared hypothesis — but "significantly reversed" was an artifact of
evaluating on 6x more images than a proper held-out split allows, not a
finding that survives the team's current methodology.

**A caveat that cuts the other way:** the hyperparameters and the two bug
fixes above (`DEVIATIONS.md` items 8 and 10) were chosen by inspecting
extreme examples across the *entire* 8,652-image set, not restricted to
train/val. Under the protocol's own rule ("every choice ... on val only"),
that's a methodology violation — these test images were already looked at,
informally, while debugging the pipeline. The test numbers above are a
correct application of the protocol's split and pooling definitions, but
not a fully clean held-out evaluation in its stricter sense.
