# Protocol: object-height-consistency, frozen before results

Written while the full 8,652-image batch run was still in progress, no
scores inspected yet. See `DEVIATIONS.md` for the implementation decisions
this depends on.

## Declared direction (pre-registered per spec Sec 7)

**Higher dispersion (chi2_nu) = predicted generated. Lower = predicted
real.** A generator can draw each floor-standing object at a locally
plausible size without the set being consistent with one camera; a real
photo's objects should imply one camera height up to prior/pixel noise.

## Frozen hyperparameters

| Parameter | Value | Source |
|---|---|---|
| `sigma_px` | 3.0 | Sec 2.4's "2 to 4 px" range, midpoint-ish |
| `sigma_hz` | `gravity_uncertainty_rad * ||diag(K[:2,:2])||` | approximation, see note below |
| `same_class_logstd` | 0.05 | placeholder (Sec 4.2 fit deferred, DEVIATIONS.md #5) |
| `min_mask_height_px` | 16 | halved from spec's 32px for this dataset's 256x256 images |
| `border_margin_px` | 2 | |
| `horizon_margin_px` | 15px | spec's own example value, Sec 3 filter 5 |
| `occlusion band` | 5px, 30% overlap threshold | spec's own example values, Sec 3 filter 3 |
| `min_person_aspect` | 2.0 | spec's own example value, Sec 3 filter 6 |
| detector | YOLOv8s-seg, conf >= 0.25 | DEVIATIONS.md #7 |
| GeoCalib weights | `pinhole` | only weights shipped for this package |
| `dedup_iou_thresh` | 0.5 | DEVIATIONS.md #8 |
| `dedup_iomin_thresh` | 0.8 | added after the first scored run, DEVIATIONS.md #10a |
| `max_mask_height_frac` | 0.8 | added after the first scored run, DEVIATIONS.md #10b |

**Note on the two post-hoc thresholds:** `dedup_iomin_thresh` and
`max_mask_height_frac` were not in the original freeze — they were added
after inspecting extreme-score examples qualitatively (DEVIATIONS.md #10),
same discipline as item 8's original dedup fix. Both were chosen from a
gap in a sampled, label-blind distribution (mask-height fraction: real
examples clustered either under 0.63 or over 0.8, with nothing in
between; same logic for the IoU-vs-iomin split) before checking what
either threshold did to the AUROC, not tuned to move the result.

**Note on `sigma_hz`:** converts GeoCalib's `gravity_uncertainty` (radians)
to an approximate pixel uncertainty in the horizon's position via a
small-angle linear approximation using the focal lengths. This is a rough
stand-in, not derived from GeoCalib's own `covariance` output (which gives
roll/pitch/gravity/focal uncertainties separately, not a single horizon-px
number) — acceptable for an order-of-magnitude variance term, flagged here
so it isn't mistaken for an exact propagation.

## Primary vs. secondary score

- **Primary: `chi2_nu`** (Sec 5.2, mean-based reduced chi-square).
- **Secondary:** `chi2_nu_robust` (median-based), `same_class_dispersion`
  (reported but likely near-unusable in v1 given coverage, see below),
  `max_pairwise_discrepancy`.
- **Not relied on for scoring:** `camera_height_m` (absolute), per Sec 5.5's
  own warning that this is exactly the kind of prior-matching test that
  reversed for the other methods in this project.

## Scope: v1 only

Hand-table priors (`DEVIATIONS.md` #4), no Sec 4.2 ALS fit, no open-vocab
classes (`DEVIATIONS.md` #6). Abstain when `N < 2`, exactly per spec Sec 5.7.

## Coverage, measured before any scoring claim (Sec 9's go/no-go)

A 40-image pilot on the `real` split alone found 4/40 (10%) reached
`N >= 2`. That is below the spec's own 20% go/no-go bar, and `person` was
absent from every qualifying image in that pilot (this dataset's indoor
captions skew bathroom/kitchen, not person-heavy) — a bad sign for Sec
4.2's gauge-fixing anchor too, independent of whatever the full-set number
turns out to be. The full-dataset coverage number (per generator) is
reported first in `RESULTS.md`, before any AUROC claim, per the spec's own
ordering.

## Relationship to the shared evaluation_protocol (added later)

All the hyperparameters above, and the two bug fixes in `DEVIATIONS.md`
item 10, were frozen/chosen before `evaluation_protocol/EvaluationProtocol.md`
existed, using the full 8,652-image set rather than a train/val split. They
are not retroactively "val-only" choices in that protocol's sense — see
`RESULTS.md`'s "Re-evaluation under the shared protocol" section for the
test-split numbers this produces and an explicit caveat about that gap.
