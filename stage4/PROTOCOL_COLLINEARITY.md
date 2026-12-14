# Protocol: collinearity across occluders

Frozen 2026-11-18, before any real-data scoring run. Not edited after a real
run happens, per `SPEC_COLLINEARITY.md`'s own rule (same convention the spec
cites for `stage3/PROTOCOL_VP.md`).

## Hyperparameters

| Parameter | Value | Rationale |
| --- | --- | --- |
| `angle_thresh_deg` | 3.0 | Spec candidate. `sweep_hyperparams.py`'s synthetic noise floor on perfectly-rendered collinear pairs: median 0.004°, p95 0.012° — 3.0° leaves a ~250x margin, and the false-accept rate on synthetic unrelated pairs stays low (2%) at this value. |
| `perp_thresh_frac` | 0.01 | Spec candidate range was 0.5-1%; the synthetic noise floor's p95 (0.72% of diagonal) sits right under the spec's 0.75% midpoint, leaving no margin for real-image noise (JPEG blocking, lens distortion, anti-aliasing) on top of the clean synthetic baseline. Moved to the top of the candidate range (1%) instead; false-accept rate on unrelated pairs rises to 4%, accepted as the safer direction (per spec: "too tight ... real noisy detections ... get excluded as false negatives"). |
| `min_gap_frac` | 0.015 | Spec candidate midpoint (1-2%). No detector-noise argument applies here — this bound is about excluding LSD's own fragmentation of one continuous edge, not angular/perpendicular measurement noise, so it wasn't part of the sweep. |
| `max_gap_frac` | 0.275 | Spec candidate midpoint (25-30%), same reasoning as above. |
| `min_length_frac` (LSD) | 0.02 | Stage3 convention value, reused as the spec directs. |

## Primary aggregate

**Mean** of the two normalized per-pair residuals, averaged over all candidate
pairs in the image — matches the spec's own primary-score wording (§4). Median
and best-single-pair are still computed and reported as secondary aggregates.

This was an explicit open question for the team (spec §8) and has not been
confirmed by Yahu/Alexander/Jiankang; treat as provisional until they weigh in.

## V1/V2 scope

V1 only: no object-aware occluder-content filter (spec §2's v2 extension is
out of scope for this round, per the spec's own recommendation).

## Declared direction of effect

**Lower residual (mean/median/best score) = real.** Real photos' occluded
line-segment pairs are hypothesized to resume more precisely collinear than
generated images' do, because generators don't explicitly track hidden 3D
geometry behind objects they paint in. This direction is fixed now and will
not be flipped after seeing results, per the spec's stated rule (same
convention as `PROTOCOL_VP.md`).

## Known deviation from the spec

`stage4/collinearity_geometry.py`'s `detect_lines`/`segments_to_lines` are a
self-contained LSD line detector, not an import from `stage3/vp_geometry.py`
as the spec directs — `stage3` does not exist in this repo, or in the
teammate repo checked (`alexandertsai/cs180-aigc-detection`, which has
`stage1`/`stage2` only). Dedupe against `stage3`'s version once that lands.

The spec §6 confound-check claim ("Stage 3 found line-count alone beat the
geometric score ... 0.637 vs. 0.528") is dropped from this protocol: it
cites numbers that don't trace to any file in either repo checked. The
confound check itself (report AUROC for raw pair/line count alongside the
geometric residual) still runs — just without that unverifiable prior result.
