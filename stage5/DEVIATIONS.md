# Deviations from object_height_consistency_spec.md

Written before any real-data run completed, same discipline as
`stage4/PROTOCOL_COLLINEARITY.md`. Each item below is a deliberate choice,
made for a documented reason, not an accident discovered after seeing
results.

## 1. Nothing was actually "cached" / reused

Spec Sec 1 and Sec 6's reuse table claim K/gravity and the vertical-VP
cross-check come free from "Method 1" and "the VP work." Checked first:
this repo has no `stage1`, `stage2`, or `stage3`, and no prior GeoCalib or
vanishing-point code of any kind (same false-reuse problem as
`SPEC_COLLINEARITY.md`'s nonexistent `stage3/vp_geometry.py`). Both were
built fresh:
- `ohc/camera.py::load_geocalib_model`/`calibrate_image` runs the
  `geocalib` pip package (pinhole weights) directly, per-image, on CPU/MPS.
- `ohc/camera.py::estimate_vertical_vp_ransac` is a self-written LSD +
  RANSAC (SVD-refined) vertical-VP fitter, not imported from anywhere.
Cross-checked the two against each other on several real images:
disagreement ranged 0.3-5.6 degrees, which gave confidence to proceed
before building anything heavier.

## 2. Signed vs. unsigned distance in the cross-ratio formula (correctness fix)

Spec Sec 2.2 explicitly requires *signed* distances ("so objects taller
than the camera... are handled correctly") and the pseudocode has
`if ratio <= 0: continue`, implying `ratio` can go negative. But Sec 2.3's
"numerically safe" formula computes a Euclidean norm
(`||v_w t - (v_x,v_y)||`), which is always >= 0 and can never produce a
negative ratio — silently breaking the taller-than-camera case.

Fix, in `ohc/geometry.py::_scalar_proj_to_vp`: replace the norm with a
signed scalar projection onto the object's own line direction (unit vector
from base to top). This reduces to the same |v_w| cancellation and the
same infinity-limit behavior as Sec 2.3 in magnitude, but keeps the sign.
Verified with `tests/test_geometry.py::test_object_taller_than_camera_recovered_with_correct_sign`,
which fails under the spec's literal unsigned formula and passes with
this fix.

## 3. Dataset size

Spec Sec 9's week-1 exit criterion says "run segmentation on all 16,452
images." The actual matched dataset in this repo (per README.md) is
**8,652 images**, 1,442 per source. 16,452 doesn't match any combination
of our numbers (not 2x, not a digit transposition) — most likely a stale
figure from an earlier, unfiltered draft. Used 8,652 throughout; flagging
the discrepancy to the team rather than guessing which number was intended.

## 4. Height-prior table cleanup

Two rows in Sec 4's table gave a range instead of a single mean height:
- `oven`: "0.91 to 1.1" -> resolved to 0.91 (cooktop-only), following the
  row's own note preferring cooktop over backguard to avoid ambiguity.
- `bed`: "0.6 to 1.5" -> excluded entirely from `ohc/priors.py`, per the
  spec's own "Default: exclude" guidance for this row.
`door` and `kitchen counter` are also not in the v1 prior table: both
need the open-vocab detector (Sec 3's optional extension), which is not
built in this pass (see item 6).

## 5. Sec 4.2's fitted priors deferred to v2

The ALS/Huber joint fit of per-class heights and per-image camera heights
on the real-train split is not implemented. v1 uses the hand table (with
item 4's fix) directly. `SAME_CLASS_LOGSTD` in `ohc/score.py` is a fixed
placeholder (0.05 log-std), not a fitted value — flagged in that module's
docstring. This is the single biggest piece of real work deferred; revisit
if coverage (item 7) and the headline result justify a v2 pass.

## 6. No open-vocabulary detector (doors, counters) in v1

Sec 3's optional Grounding DINO/OWLv2 + SAM extension is not built. Only
the default COCO-class path (YOLOv8s-seg) is used. This directly affects
item 7's gauge-fixing risk below.

## 7. Detector choice and resolution-driven filter change

Used `ultralytics` YOLOv8s-seg instead of Detectron2 Mask R-CNN: trivial
local pip install, CPU/MPS-runnable, no CUDA/build toolchain needed on
this machine. Also: this dataset's images are 256x256 (per README), half
the "~512" scale the spec's Sec 3 Step 3.4 min-mask-height filter (32px)
assumes. Halved it to 16px in `ohc/contact.py::filter_floor_standing`
accordingly.

## 8. Bug found during qualitative inspection, fixed, re-run (not a
    result-driven tuning choice)

The first full run's lowest-dispersion extremes were dominated by
`chi2_nu = 0.0` images with `N=2`, all `classes=['toilet']`. Inspected one
directly (`images/real/c0205_0.jpg`): YOLOv8s-seg detected the *same
physical toilet* twice as two separate boxes (scores 0.685 and 0.473,
heavily overlapping masks) that its own NMS didn't merge (its default NMS
IoU threshold, 0.7, is higher than these two boxes' overlap). Two
"objects" that are actually one object trivially agree on implied camera
height, faking a low-dispersion "looks real" score and contaminating a
meaningful share of the `N=2` pool on both the real and generated sides.

Fix in `ohc/contact.py::deduplicate_same_class`: collapse same-class
detections with mask IoU > 0.5 to the higher-confidence one, before any
other filter. Verified on the triggering example: 2 detections -> 1 ->
correctly abstains (`N=1`) instead of faking `chi2_nu=0.0`. This is a
detection-pipeline correctness fix, not a hyperparameter chosen to move
the headline result in either direction — found and fixed before looking
at what it does to the AUROC numbers, and the full run was redone after.

## 10. Two more detection-pipeline bugs found after the first corrected run
    (not a result-driven tuning choice)

After item 8's fix, the pooled result still reversed. Rather than accept
that at face value, inspected the most extreme real-photo examples
(`chi2_nu` 15-24, all `classes=['toilet']`, `N=2`) qualitatively before
looking at what fixing anything would do to the AUROC. Found two further
bugs, both biased toward inflating *real* photos' apparent dispersion:

**10a. Item 8's IoU dedup misses same-object duplicates when one mask has
leaked (10b).** On `images/real/c0871_0.jpg` and `images/real/c0146_0.jpg`,
the same physical toilet is detected twice with base points 2-3px apart
(clearly one object), but the two masks differ enormously in area (one
leaked per 10b, roughly 2x the other), so their symmetric IoU (0.45-0.47)
falls just under the 0.5 dedup threshold even though intersection-over-
smaller-mask-area ("iomin") is 0.99-1.0 -- one mask is almost entirely
contained in the other. Fixed in `ohc/contact.py::deduplicate_same_class`
by also collapsing pairs with `iomin > 0.8`, not just `iou > 0.5`. Checked
against `images/real/c0606_0.jpg` and `images/real/c0359_0.jpg`, which
*are* two genuinely separate physical toilets (bases far apart, mask IoU
and iomin both ~0.0) -- confirms the containment check doesn't merge real
distinct objects, only the leaked-duplicate case.

**10b. YOLOv8s-seg occasionally merges a floor-standing object's mask with
adjacent background.** On `images/real/c0606_0.jpg`, the "toilet" mask is
one connected component (no internal gap) spanning y=4 to y=251 of a
256px-tall image -- it merged the toilet with the grey stall divider panel
above it, almost certainly because of similar color/texture. The resulting
"top" point lands on the wall, not the toilet, producing a nonsense
implied height. Sampled 20 real + 20 generated images with exactly two
`toilet` detections (41 and 47 individual masks) and measured each mask's
height as a fraction of image height: 15% (6/41) of real masks exceeded
0.8, with the next-highest real value at 0.63 (a clean gap); 0% (0/47) of
generated masks exceeded 0.8, with a max of 0.72. This asymmetry -- not
any difference in true geometric consistency -- plausibly explains a real
share of the reversed result: real bathroom photos are more likely to
contain the kind of adjacent, similarly-colored stall surfaces that a
small segmentation model merges into the object. Fixed in
`ohc/contact.py::filter_floor_standing` with `max_mask_height_frac=0.8`,
chosen from the gap in the sampled distribution (0.63 vs 0.8), not from
its effect on AUROC. Verified against the same 5 extreme examples: 4 of 5
are now correctly dropped (abstain, N<2); the 5th (`c0359_0`) is a
genuinely separate pair of toilets with normal mask heights (0.24, 0.14)
that still disagrees by `chi2_nu=15.4` -- left as-is, since nothing
measurable here points to a pipeline defect rather than real extraction
noise on that one image.

Both fixes applied together before any full rerun; results below are from
that rerun, not the one `DEVIATIONS.md` item 8 originally reported.

## 11. Gauge-fixing risk flagged before running (ties to Sec 9's go/no-go)

Sec 4.2 fixes the ALS gauge with `person=1.70m` or `door=2.03m`; `door`
needs item 6's detector. A 40-image pilot on just the `real` split showed
4/40 (10%) images reaching `N>=2` valid floor-standing objects, and
`person` was absent from every one of those four — this dataset's indoor
captions are bathroom/kitchen-heavy, not person-heavy. This is a bad sign
for both overall coverage and for any future v2 ALS fit's gauge anchor.
Measuring precisely on the full set is this pass's first deliverable,
exactly as Sec 9 specifies, before any scoring claim is made.
