# Results: object-height consistency, COCO-matched pilot

Method: `stage5/ohc/`, hyperparameters frozen in `stage5/PROTOCOL_METROLOGY.md`
before this run. Spec deviations (including one correctness bug found and
fixed mid-pass) are in `stage5/DEVIATIONS.md`. Declared direction:
**higher dispersion (chi2_nu) = predicted generated, lower = predicted real.**

Dataset: the same full `coco_indoor_trainval.zip` used for the collinearity
pilot — 8,652 images, 1,424 caption groups, 1 real + 5 generators (DALL·E 3,
Midjourney, SD2.1, SD3, SDXL) per caption.

A slide version of this report, with the pipeline figure and the example
gallery below, is at `metrology_result.pptx` in this directory.

## Headline result: coverage is low, and the effect is reversed

**Coverage: 1,395 / 8,652 images (16.1%)** reached the `N >= 2` valid
floor-standing-object minimum needed to compute a dispersion score at all —
below the spec's own 20% go/no-go bar (Sec 9). Per generator:

| Generator | Scored | Total | Coverage |
| --- | --- | --- | --- |
| dalle3 | 328 | 1442 | 22.7% |
| midjourney | 189 | 1442 | 13.1% |
| real | 199 | 1442 | 13.8% |
| sd21 | 227 | 1442 | 15.7% |
| sd3 | 155 | 1442 | 10.7% |
| sdxl | 297 | 1442 | 20.6% |

This matches the "honest scope note" in the spec itself: this dataset's
indoor captions are bathroom/kitchen-heavy, and most of those photos have
exactly one floor-standing reference object (one toilet, one oven) — too
few for a dispersion statistic. `person` was essentially never available as
the gauge-fixing anchor Sec 4.2 calls for.

**On the subset that does produce a score, the primary metric (chi2_nu,
the reduced chi-square dispersion across objects) is significantly *below*
chance, in the direction opposite the pre-registered hypothesis:**

**Pooled AUROC: 0.393 (95% CI 0.350–0.436).** Real photos' floor-standing
objects imply *more* scattered camera heights than generated images' do —
the reverse of "a generator can't keep its object scales consistent with
one camera." Every generator individually falls on the same side of 0.5:

| Generator | AUROC | 95% CI | n scored |
| --- | --- | --- | --- |
| dalle3 | 0.368 | 0.323–0.417 | 527 |
| midjourney | 0.339 | 0.289–0.393 | 388 |
| sd21 | 0.432 | 0.380–0.485 | 426 |
| sd3 | 0.427 | 0.369–0.482 | 354 |
| sdxl | 0.408 | 0.360–0.454 | 496 |

Secondary aggregates agree: `chi2_nu_robust` (median-based) pooled AUROC
0.400 (CI 0.356–0.446); `max_pairwise_discrepancy` pooled AUROC 0.404 (CI
0.359–0.447). `same_class_dispersion` is reported in `results.jsonl` but is
rarely computable (needs 2+ objects of the *same* class) and isn't used
here. This consistent, CI-excludes-0.5 reversal is exactly the kind of
result Sec 7 asked us to pre-register a direction for, given "the reversal
history" — and it reversed again, on a different geometric cue than the
ones that reversed before.

**Illustrative threshold (median split), pooled real vs. any-generated:**
accuracy 0.469, precision 0.826, recall 0.482, F1 0.609, **balanced
accuracy 0.437** — below the 0.5 chance line, consistent with the AUROC.
The high precision number is again a base-rate artifact (this scored
subset is 857 generated to 199 real, base rate 0.857, almost exactly the
precision) — balanced accuracy and AUROC are the numbers to trust.

## A real correctness bug was found and fixed before this result

Mid-analysis, the lowest-dispersion extremes were dominated by images where
YOLOv8s-seg had detected the *same physical object twice* (two overlapping,
unmerged boxes for one toilet) — two "objects" that are actually one
trivially agree on implied camera height, faking a perfect real-looking
score. Fixed with an IoU-based same-class deduplication step
(`ohc/contact.py::deduplicate_same_class`) before any scoring, and the full
8,652-image run was redone from scratch. The numbers above are from the
corrected run. Full details in `DEVIATIONS.md` item 8.

## Confound check

Per the same methodology as the collinearity pilot: raw floor-standing
object count `N` (no geometry at all) against the label:

| Generator | AUROC (N) |
| --- | --- |
| dalle3 | 0.624 |
| midjourney | 0.526 |
| sd21 | 0.526 |
| sd3 | 0.473 |
| sdxl | 0.589 |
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
(`images/real/c1216_0.jpg`, chi2_nu = 0.0004): a row of four COCO-"toilet"
detections (these are actually urinals — COCO's label set has no separate
class for them) in a public restroom. All four imply camera heights within
a centimeter of each other (0.71–0.73 m) — exactly the geometric signature
the method is designed to catch, genuinely one camera, one height, several
standardized fixtures.
![works: real, low score](examples/works_real_low_score.png)

**Works — generated photo, correctly high dispersion**
(`images/sdxl/c0950_0.jpg`, chi2_nu = 101.0): an SDXL kitchen with torn
paper debris scattered on the floor (a common SDXL clutter artifact). The
oven and refrigerator implied wildly different camera heights (max
pairwise discrepancy 7.76 sigma) — plausibly because the floor clutter
disrupts the base-point extraction for the oven, not necessarily because
the generator "doesn't understand scale." A real caveat for this example:
the method can't distinguish "the generator is geometrically inconsistent"
from "a messy real-looking floor fooled the object detector's base point."
![works: generated, high score](examples/works_generated_high_score.png)

**Fails — real photo, false positive**
(`images/real/c1360_0.jpg`, chi2_nu = 89.8): a real bathroom with a toilet
and a person. The toilet's extracted "top" point reads 1.70 m — a real
toilet is about 0.75 m — almost certainly because the base/top extraction
in this cluttered scene (flowers, a dresser, hanging towels beside the
toilet) locked onto the wrong mask extent. This is a base/top-extraction
failure, not a camera-geometry failure, and it's the single largest
contributor to this image's residual.
![fails: real, high score](examples/fails_real_high_score.png)

**Fails — generated photo, false negative**
(`images/midjourney/c0239_0.jpg`, chi2_nu ≈ 0.0000004): Midjourney rendered
a dilapidated two-toilet bathroom (peeling tile, debris) where both toilets
land at *exactly* 0.73 m implied camera height. The generator got the
relative scale between the two fixtures essentially perfect — there's
nothing geometrically wrong here for this method to catch, even though a
human would clearly spot the scene as AI-generated from the texture and
architecture, not the geometry.
![fails: generated, low score](examples/fails_generated_low_score.png)

## Recommendation

As implemented, this cue doesn't just fail to separate real from
generated — on the ~16% of images where it produces a score at all, it's
significantly anti-correlated with the hypothesis, consistently across all
five generators. Combined with coverage below the spec's own go/no-go
threshold, I'd recommend against investing further in this v1 approach
before investigating *why* the direction reversed: the two "fails" examples
above suggest base/top-point extraction noise (not generator scale errors)
may dominate the signal on this specific, often-cluttered bathroom/kitchen
dataset — which would also explain why real photos, often messier than
generated ones, show *more* dispersion. Worth checking before trying this
method's Sec 4.2 (fitted priors) or the open-vocab door/counter extension:
neither fixes a reversed sign driven by extraction noise rather than by
real vs. generated scale consistency.
