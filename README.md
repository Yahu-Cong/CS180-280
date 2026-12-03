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
- Full details: [evaluation_protocol/EvaluationProtocol.md](evaluation_protocol/EvaluationProtocol.md).

## Dataset
MS COCOAI: real MS COCO photographs and images from five generators (Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL·E 3, Midjourney v6), all generated from the captions of the real photographs.

We use only its training and validation splits, because the test split contains transformed copies of the images (flipped, half-brightness, noisy, JPEG-compressed). Indoor scenes are selected by caption (room words such as kitchen, bathroom, bedroom, living room; 7 outdoor captions removed). This gives 1,424 captions and 8,652 images, 1,442 per source (real and each generator). All images are center-cropped, resized to 256 × 256 and re-encoded as JPEG quality 95.

**Fixed split.** Caption groups are assigned by a hash of the caption (70 / 15 / 15), with a few groups merged because some Midjourney images are identical under different captions. Train has 999 caption groups (6,072 images), val 207 (1,254) and test 218 (1,326). Each group is one folder holding the real photograph and its five generated images. The images are not stored in this repository.

## Dataset confounds

All four 3D-consistency cues tried so far (collinearity, metrology, the
specular-highlight proxy, and — in the companion `cs180-aigc-detection`
repo — vanishing-point orthogonality and depth-normal disagreement) came
back chance-level or significantly reversed. Two independent,
dataset-construction confounds (resize ratio to 256×256, and real photos'
center-crop vs. every generator's native square output) explain a
meaningful share of this, quantified in
[DATASET_CONFOUNDS.md](DATASET_CONFOUNDS.md).

## Limitations
Indoor scenes are dominated by bathrooms and kitchens; the generators are from 2023–24; the scale is small; and the pretrained models that estimate 3D cues make their own mistakes.
