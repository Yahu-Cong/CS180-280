# Detecting AI-Generated Images Using 3D Cues

COMPSCI 180/280 course project. Team: Yahu Cong, Alexander Tsai, Jiankang Chang, Arjun Arin Nanduri.

## Motivation
Real photographs come from physical 3D scenes. Image generators learn from 2D images and are not forced to respect 3D structure. If so, 3D cues recovered from a single image could reveal whether the image is real or generated.

## Research question
Can 3D cues inferred from a single image tell real photographs from AI-generated images?

## Experimental setup
- **Task:** classify indoor images as real or AI-generated (generated = positive).
- **Splits:** one fixed train / val / test split, grouped by caption so that a real photograph and the images generated from its caption never fall on different sides. Train fits models, val makes every choice (settings, thresholds, early stopping), and test is used once for the reported numbers.
- **Metrics:** AUROC per generator against the real images, pooled AUROC as the mean of the five generator values, and 95% bootstrap intervals over caption groups.
- Shared evaluation rules: [evaluation_protocol/EvaluationProtocol.md](evaluation_protocol/EvaluationProtocol.md).

## Dataset
MS COCOAI: real MS COCO photographs and images from five generators (Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL·E 3, Midjourney v6), all generated from the captions of the real photographs.

We use only its training and validation splits, because the test split contains transformed copies of the images (flipped, half-brightness, noisy, JPEG-compressed). Indoor scenes are selected by caption (room words such as kitchen, bathroom, bedroom, living room; 7 outdoor captions removed). This gives 1,424 captions and 8,652 images, 1,442 per source (real and each generator). All images are center-cropped, resized to 256 × 256 and re-encoded as JPEG quality 95.

**Fixed split.** Caption groups are assigned by a hash of the caption (70 / 15 / 15), with a few groups merged because some Midjourney images are identical under different captions. Train has 999 caption groups (6,072 images), val 207 (1,254) and test 218 (1,326). Each group is one folder holding the real photograph and its five generated images. The images are not stored in this repository.

## Results at a glance

Pooled test AUROC (mean of the five generators, 95% bootstrap interval over caption groups) and AUROC on 220 held-out FLUX.1 [schnell] images. Final report: [final_report/final_report.pdf](final_report/final_report.pdf). Blog: [blog/index.html](blog/index.html). Long-form notes: [writeup.md](writeup.md).

| Method | Test AUROC | FLUX AUROC |
|---|---|---|
| Hand-written 3D rules (collinearity, object height, two-plane line, three-plane vertex, depth–normal) | 0.41–0.52 | 0.38–0.50 |
| Texture regularity (300-image validation pilot) | 0.598 | 0.52–0.55 |
| Six depth statistics | 0.618 [0.580, 0.658] | 0.512 |
| Point cloud (MoGe-2) + Concerto, random weights | 0.771 [0.737, 0.805] | 0.685 |
| CNN on depth and normal maps | 0.867 [0.842, 0.893] | 0.806 |
| Point cloud (MoGe-2) + Sonata, geometry only | 0.870 [0.845, 0.896] | 0.748 |
| **Point cloud (MoGe-2) + Concerto, geometry only** | **0.888 [0.861, 0.912]** | **0.774 [0.730, 0.814]** |
| Point cloud (MoGe-2) + Concerto, geometry + colour | 0.935 [0.915, 0.953] | 0.853 [0.817, 0.883] |
| **Point cloud (Depth Anything V2) + Concerto, geometry only** | **0.884 [0.858, 0.909]** | **0.796 [0.759, 0.834]** |
| AEROBLADE (baseline) | 0.723 [0.696, 0.750] | 0.910 |
| NPR / CNNSpot (ImageNet) / UnivFD (baselines) | 0.977 / 0.996 / 0.997 | 0.977 / 0.963 / 0.994 |

Where things are:
- Hand-written cues: [stage4/](stage4/) (collinearity, texture), [stage5/](stage5/), [plane_reproj/](plane_reproj/) with outputs in [results/](results/); depth–normal: [depth_normal/](depth_normal/).
- 3D reconstruction + pretrained 3D encoder: [3d_reconstruction/recon3d/](3d_reconstruction/recon3d/), summary in [result/yahu_recon3d_result.md](result/yahu_recon3d_result.md).
- Appearance baselines: [baselines/](baselines/), summary in [result/yahu_result.md](result/yahu_result.md).
- FLUX and AbstractEdit evaluation: [result/abstractedit_flux_results.md](result/abstractedit_flux_results.md), generation script in [unseen_generators/](unseen_generators/).
- Second depth model and probing of the 3D classifier (Colab): [colab/](colab/), outputs in [colab/results/](colab/results/).

## Dataset caveat

Sources are resized from different native resolutions (about 270 to 1024 px), and real photos are center-cropped while generated images are natively square. Simple density features (for example the raw number of detected lines) pick this up; see [DATASET_CONFOUNDS.md](DATASET_CONFOUNDS.md). The 3D classifier's score does not track the resize ratio ([confound_check/](confound_check/)), but a common-resolution rerun has not been done.

## Limitations
Indoor scenes are dominated by bathrooms and kitchens; the generators are from 2023–24; the scale is small; and the pretrained models that estimate 3D cues make their own mistakes.
