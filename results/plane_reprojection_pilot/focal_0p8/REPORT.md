# Plane-intersection reprojection pilot

Exploratory sample; higher error was declared to predict generated images before scoring.
The image-only sharpness control is evaluated on exactly the same matched caption pairs.
Confidence intervals resample captions, not individual images. Very small groups cannot establish detection performance.

| Source | Sampled | Annotated eligible | Scored | Coverage |
|---|---:|---:|---:|---:|
| real | 8 | 2 | 1 | 12.5% |
| sd21 | 8 | 2 | 2 | 25.0% |
| sdxl | 8 | 3 | 3 | 37.5% |
| sd3 | 8 | 5 | 5 | 62.5% |
| dalle3 | 8 | 0 | 0 | 0.0% |
| midjourney6 | 8 | 3 | 2 | 25.0% |

| Generator | Matched captions | Geometry AUROC [95% CI] | Sharpness AUROC | Median real / generated error |
|---|---:|---|---:|---|
| sd21 | 1 | 1.000 [N/A] | 1.000 | 0.00512 / 0.00742 |
| sdxl | 1 | 1.000 [N/A] | 0.000 | 0.00512 / 0.01573 |
| sd3 | 1 | 1.000 [N/A] | 1.000 | 0.00512 / 0.01129 |
| dalle3 | 0 | N/A | N/A | N/A |
| midjourney6 | 1 | 1.000 [N/A] | 0.000 | 0.00512 / 0.00935 |

## Interpretation limits

Eligibility was judged from RGB before inspecting depth or scores, with source labels omitted from contact sheets.
This is agent-assisted visual annotation, not independently reviewed human ground truth. Image appearance can still reveal its source.
Depth and calibration are frozen model estimates, not ground truth. The tested signal includes their errors.
Ineligible and geometrically rejected images remain in scores.jsonl and coverage denominators.
The image baseline is a simple artifact control, not a state-of-the-art detector.
The checkout contains no existing depth–normal scores or implementation; a fusion/held-out-generator claim is not made by this pilot.
No parameters or score direction were selected using these source labels.
